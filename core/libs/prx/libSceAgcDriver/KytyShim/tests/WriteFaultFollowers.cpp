#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#include "prx/libkernel/include/Api.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

using namespace Libs::Graphics;

constexpr uint64_t Page         = TRACKER_PAGE_SIZE;
constexpr uint64_t Block        = 0x10000;
constexpr uint64_t Spacing      = 0x100000;
constexpr uint64_t GuestBytes   = 8 * Spacing;
constexpr int      CpuReadWrite = 0x03;
constexpr uint32_t Pages        = 6;
constexpr uint64_t Written      = 64;

struct Fixture {
	GuestGpu&                    gpu;
	CommandScheduler&            scheduler;
	BufferCache&                 buffers;
	std::array<uint64_t, Pages>  pages {};
	uint64_t                     stranger = 0;

	void GpuWrites(uint32_t first, uint32_t last, uint32_t value, bool submit) {
		gpu.SendCommandSync([&] {
			for (auto i = first; i < last; i++) {
				(void)buffers.ObtainBuffer(pages[i], Written, true, false);
				buffers.FillBuffer(pages[i], Written, value + i, false);
			}
			(void)buffers.CommitWriteTicks();
			if (submit) {
				scheduler.Wait(scheduler.CurrentTick());
			}
		});
	}

	[[nodiscard]] bool GpuOwned(uint64_t page) {
		bool owned = false;
		gpu.SendCommandSync([&] { owned = buffers.IsRegionGpuModified(page, Page); });
		return owned;
	}

	[[nodiscard]] static uint32_t Memory(uint64_t address) {
		uint32_t value = 0;
		return Libs::LibKernel::Memory::TryReadBacking(address, &value, sizeof(value)) ? value : 0xdeadbeef;
	}
};

const char* CheckFollowers(Fixture& test, bool on) {
	auto& buffers = test.buffers;
	test.GpuWrites(0, Pages, 0x1000, true);
	for (uint32_t i = 0; i < Pages; i++) {
		if (!test.GpuOwned(test.pages[i])) {
			return "a GPU fill did not make its page GPU-dirty";
		}
	}
	for (uint32_t i = 0; i < Pages; i++) {
		(void)buffers.InvalidateFaultedPage(test.pages[i] + 8);
		if (test.GpuOwned(test.pages[i]) || !buffers.IsRegionCpuDirty(test.pages[i], Page)) {
			return "a write fault did not hand its page to the CPU";
		}
		if (test.Memory(test.pages[i]) != 0x1000 + i) {
			return "a write fault did not bring the GPU bytes of its page back";
		}
	}

	test.GpuWrites(0, Pages, 0x2000, true);
	test.gpu.SendCommandSync([&] {
		(void)buffers.ObtainBuffer(test.stranger, Written, true, false);
		buffers.FillBuffer(test.stranger, Written, 0x7777, false);
		(void)buffers.CommitWriteTicks();
		test.scheduler.Wait(test.scheduler.CurrentTick());
	});
	(void)buffers.InvalidateFaultedPage(test.pages[0] + 8);
	if (test.Memory(test.pages[0]) != 0x2000) {
		return "the faulted page has old bytes in the second round";
	}
	for (uint32_t i = 1; i < Pages; i++) {
		if (test.GpuOwned(test.pages[i]) == on) {
			return on ? "a page written before was not copied along with a write fault"
			          : "a write fault copied another page with the switch off";
		}
		if (on && test.Memory(test.pages[i]) != 0x2000 + i) {
			return "a page copied along does not have the bytes of the GPU";
		}
		if (on && buffers.IsRegionCpuDirty(test.pages[i], Page)) {
			return "a page copied along was marked written by the CPU";
		}
	}
	if (!test.GpuOwned(test.stranger)) {
		return "a page the guest never touched was copied along";
	}
	for (uint32_t i = 1; i < Pages; i++) {
		(void)buffers.InvalidateFaultedPage(test.pages[i] + 8);
		if (!buffers.IsRegionCpuDirty(test.pages[i], Page) || test.GpuOwned(test.pages[i]) ||
		    test.Memory(test.pages[i]) != 0x2000 + i) {
			return "a write after the copy did not reach the CPU state with the bytes of the GPU kept";
		}
	}

	test.GpuWrites(0, Pages, 0x3000, true);
	test.GpuWrites(Pages - 1, Pages, 0x4000, false);
	(void)buffers.InvalidateFaultedPage(test.pages[0] + 8);
	if (!test.GpuOwned(test.pages[Pages - 1])) {
		return "a page with a GPU write that was not submitted yet was copied along";
	}
	(void)buffers.InvalidateFaultedPage(test.pages[Pages - 1] + 8);
	if (test.Memory(test.pages[Pages - 1]) != 0x4000 + Pages - 1) {
		return "the newest GPU write of a page was lost";
	}

	for (uint32_t round = 0; round < 200; round++) {
		const auto value = 0x10000 + round * 16;
		test.GpuWrites(0, Pages, value, true);
		for (uint32_t n = 0; n < Pages; n++) {
			const auto i = (n + round) % Pages;
			if ((n & 1) != 0) {
				buffers.ReadMemory(test.pages[i], 1, false, true);
			} else {
				(void)buffers.InvalidateFaultedPage(test.pages[i] + 8);
			}
			if (test.GpuOwned(test.pages[i]) || test.Memory(test.pages[i]) != value + i ||
			    test.Memory(test.pages[i] + Written - 4) != value + i) {
				return "a page has wrong bytes after many rounds of reads and writes";
			}
		}
	}
	return nullptr;
}

int Run(GraphicContext& graphics, uint64_t address, bool on) {
	RenderContext renderer(graphics);
	renderer.InitializeGpu(nullptr);
	auto&         gpu       = renderer.GetGpu();
	auto&         scheduler = renderer.GetCommandScheduler();
	auto&         buffers   = renderer.GetBufferCache();
	CommandProcessor producer(renderer, 0);
	producer.Reset();
	gpu.SendCommandSync([&] {
		if (!scheduler.Active()) {
			scheduler.Begin(producer.GetCtx(), producer.GetUcfg(), producer.GetShCtx());
		}
	});
	Fixture test {gpu, scheduler, buffers};
	for (uint32_t i = 0; i < Pages; i++) {
		test.pages[i] = address + i * Spacing + (2 * i + 1) * Page;
	}
	test.stranger = address + Pages * Spacing + 3 * Page;
	gpu.SendCommandSync([&] { (void)buffers.ObtainBuffer(address, GuestBytes, false, false); });
	const auto* failure = CheckFollowers(test, on);
	gpu.SendCommandSync([&] {
		const auto last = scheduler.CurrentTick();
		scheduler.Wait(last);
		scheduler.WaitPriorityOperations(last);
		(void)buffers.DropFreedRange(address, GuestBytes, nullptr, nullptr);
	});
	renderer.ShutdownGpu();
	if (failure != nullptr) {
		std::fprintf(stderr, "kyty_shim_write_fault_followers: FAILED: %s\n", failure);
		return 1;
	}
	return 0;
}

}

extern "C" int RunKytyWriteFaultFollowersTest() {
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	const char* setting = std::getenv("KYTY_WRITE_FAULT_FOLLOWERS");
	const bool  on      = setting == nullptr || setting[0] != '0';
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(false, true)) {
		const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
		std::fprintf(stderr, "kyty_shim_write_fault_followers: %s, no usable Vulkan device (%s)\n",
		             required ? "FAILED" : "skipped", unavailable);
		return required ? 1 : 77;
	}
	if (!gpu.graphics.CreateAllocator()) {
		std::fputs("kyty_shim_write_fault_followers: FAILED: could not create the allocator\n", stderr);
		return 1;
	}
	void* guest = nullptr;
	if (sceKernelMapFlexibleMemory(&guest, GuestBytes + Block, CpuReadWrite, 0) != 0 || guest == nullptr) {
		std::fputs("kyty_shim_write_fault_followers: FAILED: could not map guest backing\n", stderr);
		return 1;
	}
	const auto address  = reinterpret_cast<uint64_t>(guest);
	const auto failures = Run(gpu.graphics, (address + Block - 1) / Block * Block, on);
	if (sceKernelMunmap(address, GuestBytes + Block) != 0) {
		std::fputs("kyty_shim_write_fault_followers: FAILED: could not unmap guest backing\n", stderr);
		return 1;
	}
	if (failures != 0) {
		return 1;
	}
	std::printf("kyty_shim_write_fault_followers: ok (%s)\n", on ? "on" : "off");
	return 0;
}
