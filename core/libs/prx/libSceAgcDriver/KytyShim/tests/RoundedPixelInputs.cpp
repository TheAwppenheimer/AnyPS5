#include "graphics/shader/recompiler/ShaderRecompiler.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/spirv.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;

constexpr const char* Name = "kyty_shim_rounded_pixel_inputs";

constexpr std::array<uint32_t, 8> Code {
    0xc8080000u, 0xc8090001u, 0xc80c0400u, 0xc80d0401u, 0x7e044102u, 0xf8001803u, 0x00000302u, 0xbf810000u,
};

uint32_t PerVertexInputs(bool exact) {
	ShaderPixelInputInfo pixel;
	pixel.input_num                  = 2u;
	pixel.interpolator_settings[1]   = 1u;
	pixel.ps_perspective_center_vgpr = 0u;
	pixel.target_output_mode[0]      = 9u;
	Recompiler::CompileOptions options;
	options.stage                = ShaderType::Pixel;
	options.wave_size            = 64u;
	options.shader_hash          = 0xf32c0002u;
	options.input_info.pixel     = &pixel;
	options.exact_rounded_inputs = exact;
	const auto source            = Recompiler::PrepareShaderSource(Code, options);
	auto       translated        = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan              = Recompiler::IR::ExtractResourcePlan(translated.program);
	Recompiler::IR::ResourceSnapshot       snapshot;
	Recompiler::IR::ResourceSpecialization specialization;
	if (!Recompiler::IR::MaterializeResources(plan, {}, snapshot, specialization)) std::exit(1);
	const auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	if (!tools.Validate(compiled.spirv.data(), compiled.spirv.size())) {
		std::fprintf(stderr, "%s: FAILED: invalid SPIR-V\n", Name);
		std::exit(1);
	}
	uint32_t inputs = 0;
	for (size_t at = 5; at < compiled.spirv.size() && compiled.spirv[at] >> 16u != 0u; at += compiled.spirv[at] >> 16u) {
		inputs += (compiled.spirv[at] & 0xffffu) == spv::OpDecorate && compiled.spirv[at + 2] == spv::DecorationPerVertexKHR;
	}
	return inputs;
}

}

int main() {
	const auto exact = PerVertexInputs(true);
	const auto host  = PerVertexInputs(false);
	if (exact != 1u || host != 0u) {
		std::fprintf(stderr, "%s: FAILED: %u inputs read per vertex with the switch on (1 is rounded), %u with it off\n", Name, exact, host);
		return 1;
	}
	std::printf("%s: ok\n", Name);
	return 0;
}
