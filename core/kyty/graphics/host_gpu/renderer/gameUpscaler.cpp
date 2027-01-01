#include "common/logging/log.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/pssr.h"
#include "graphics/host_gpu/renderer/gpuTime.h"
#include "graphics/host_gpu/renderer/liveTest.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/upscaler/dlss.h"
#include "graphics/shader/shaderBindings.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <string>
#include <utility>

#include <fmt/format.h>

namespace Libs::Graphics {
namespace {

// Ghost of Yotei 1.008 smooths its picture with FSR 3. The depth clip pass reads the depth and the motion vectors, the accumulation pass reads
// the colour and writes the smoothed picture. Both use the constants of ffx_fsr3upscaler_common.h.
constexpr uint64_t DepthClip       = 0x0c058a34924bd568ull;
constexpr uint64_t Accumulate      = 0x287e3361f0763e54ull;
constexpr uint64_t DlssTime        = 0xd155ull; // stands for DLSS in the GPU time lists
constexpr size_t   ClipDepth       = 0;
constexpr size_t   ClipMotion      = 1;
constexpr size_t   AccumulateColor = 6;
constexpr size_t   AccumulateOut   = 9;

struct Constants {
	uint32_t render_size[2];
	uint32_t other_sizes[10];
	float    device_to_view_depth[4];
	float    jitter[2];
	float    previous_jitter[2];
	float    motion_scale[2];
	float    unknown0[9];
	float    frame_index;
	float    unknown1[4];
};
static_assert(sizeof(Constants) == 144);

// Says once per reason why the game's picture stays, so that a run without DLSS cannot pass for one with it.
void Kept(uint32_t reason, const std::string& text) {
	static std::atomic<uint32_t> told {0};
	if ((told.fetch_or(1u << reason, std::memory_order_relaxed) & (1u << reason)) == 0) {
		Log::WriteToConsoleAndLog(fmt::format("DLSS: game upscaler: {}\n", text));
	}
}

}

bool RenderExecutor::SkipsGameUpscaler(uint64_t shader_hash) const {
#if defined(KYTY_LIVE_TEST)
	if (LiveTest::GameUpscalerKept() || LiveTest::GameUpscalerBoth()) {
		return false;
	}
#endif
	return shader_hash == Accumulate && m_game_replaced && m_game_inputs_known;
}

void RenderExecutor::ReplaceGameUpscaler(CommandBuffer& buffer, const ShaderComputeInputInfo& input_info) {
	const auto  hash      = input_info.stage.module->info.shader_hash;
	const auto& resources = *input_info.stage.resources;
	if (hash == DepthClip && resources.images.size() > ClipMotion) {
		std::copy_n(resources.images[ClipDepth].dwords.begin(), 8, m_game_depth.begin());
		std::copy_n(resources.images[ClipMotion].dwords.begin(), 8, m_game_motion.begin());
		m_game_inputs_known = true;
		return;
	}
	if (hash != Accumulate) {
		return;
	}
	m_game_replaced = false;
	if (!std::exchange(m_game_inputs_known, false) || resources.images.size() <= AccumulateOut || resources.buffers.empty()) {
		Kept(0, fmt::format("inputs missing, {} images, {} buffers", resources.images.size(), resources.buffers.size()));
		return;
	}
#if defined(KYTY_LIVE_TEST)
	if (LiveTest::GameUpscalerKept()) {
		m_game_last_upscaled = 0;
		return;
	}
#endif
	ShaderBufferResource descriptor {};
	std::copy_n(resources.buffers[0].dwords.begin(), 4, descriptor.fields);
	Constants constants {};
	if (descriptor.Base48() == 0 || !LibKernel::Memory::TryReadBacking(descriptor.Base48(), &constants, sizeof(constants))) {
		Kept(1, fmt::format("constants at {:x} are not readable", descriptor.Base48()));
		return;
	}
	const auto valid = [](float value, float limit) { return std::isfinite(value) && std::abs(value) <= limit; };
	if (constants.render_size[0] == 0 || constants.render_size[1] == 0 || constants.render_size[0] > 8192 ||
	    constants.render_size[1] > 8192 || !valid(constants.jitter[0], 1.0f) || !valid(constants.jitter[1], 1.0f) ||
	    !valid(constants.motion_scale[0], 16.0f) || !valid(constants.motion_scale[1], 16.0f)) {
		Kept(2, fmt::format("constants look wrong: {}x{} jitter {} {} scale {} {}", constants.render_size[0], constants.render_size[1],
		                    constants.jitter[0], constants.jitter[1], constants.motion_scale[0], constants.motion_scale[1]));
		return;
	}
	const auto frame = static_cast<uint32_t>(m_context.GetGpu().GetFrameNum());
	Pssr::Request request {};
	std::copy_n(resources.images[AccumulateColor].dwords.begin(), 8, request.input);
	std::copy_n(resources.images[AccumulateOut].dwords.begin(), 8, request.output);
	std::copy(m_game_depth.begin(), m_game_depth.end(), request.depth);
	std::copy(m_game_motion.begin(), m_game_motion.end(), request.motion);
	request.width           = constants.render_size[0];
	request.height          = constants.render_size[1];
	request.context         = Accumulate;
	request.jitter[0]       = constants.jitter[0];
	request.jitter[1]       = constants.jitter[1];
	request.motion_scale[0] = constants.motion_scale[0] * static_cast<float>(constants.render_size[0]);
	request.motion_scale[1] = constants.motion_scale[1] * static_cast<float>(constants.render_size[1]);
	request.pre_exposure    = 1.0f;
	request.flags           = Pssr::kReverseDepth | Pssr::kAutoExposure;
	if (constants.frame_index == 0.0f || m_game_last_upscaled == 0 || frame - m_game_last_upscaled > 2) {
		request.flags |= Pssr::kReset;
	}
	m_game_last_upscaled = frame;
	if (GpuTime::Enabled()) {
		GpuTime::BeforeWork(buffer);
	}
	m_game_replaced = ProcessPssr(buffer, request, false);
	if (GpuTime::Enabled()) {
		GpuTime::AfterDispatch(buffer, DlssTime);
	}
	if (m_game_replaced) {
		Kept(3, fmt::format("replaced, rendered at {}x{}", request.width, request.height));
	} else {
		Kept(4, "no upscaler took the request");
	}
}

}
