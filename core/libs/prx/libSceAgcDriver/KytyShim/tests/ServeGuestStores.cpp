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
#include <initializer_list>

namespace {

using namespace Libs::Graphics;

constexpr uint64_t Page         = TRACKER_PAGE_SIZE;
constexpr uint64_t Block        = 0x10000;
constexpr uint64_t GuestBytes   = 4 * Block;
constexpr int      CpuReadWrite = 0x03;
constexpr uint32_t Words        = 64;

using Store = Libs::LibKernel::Memory::GuestStore;

struct Fixture {
	RenderContext&    renderer;
	GuestGpu&         gpu;
	CommandScheduler& scheduler;
	BufferCache&      buffers;
	uint64_t          page = 0;
	uint64_t          copy = 0;

	void GpuFill(uint64_t address, uint32_t value) {
		gpu.SendCommandSync([&] {
			(void)buffers.ObtainBuffer(address, Words * 4, true, false);
			buffers.FillBuffer(address, Words * 4, value, false);
			(void)buffers.CommitWriteTicks();
		});
	}
	void GpuCopy(uint64_t destination, uint64_t source) {
		gpu.SendCommandSync([&] {
			(void)buffers.ObtainBuffer(destination, Words * 4, true, false);
			buffers.CopyBuffer(destination, source, Words * 4, false, false);
			(void)buffers.CommitWriteTicks();
		});
	}
	[[nodiscard]] bool GpuOwned(uint64_t address) {
		bool owned = false;
		gpu.SendCommandSync([&] { owned = buffers.IsRegionGpuModified(address, Page); });
		return owned;
	}
	[[nodiscard]] uint64_t Tick() {
		uint64_t tick = 0;
		gpu.SendCommandSync([&] { tick = scheduler.CurrentTick(); });
		return tick;
	}
	[[nodiscard]] static uint32_t Memory(uint64_t address) {
		uint32_t value = 0;
		return Libs::LibKernel::Memory::TryReadBacking(address, &value, sizeof(value)) ? value : 0xdeadbeef;
	}
	[[nodiscard]] bool Serve(std::initializer_list<Store> stores) {
		return renderer.ServeGuestStores({stores.begin(), stores.size()});
	}
	[[nodiscard]] bool Matches(uint64_t address, const std::array<uint32_t, Words>& expected) {
		buffers.ReadMemory(address, Words * 4);
		for (uint32_t i = 0; i < Words; i++) {
			if (Memory(address + i * 4) != expected[i]) {
				std::fprintf(stderr, "word %u is %08x, not %08x\n", i, Memory(address + i * 4), expected[i]);
				return false;
			}
		}
		return true;
	}
};

const char* CheckStores(Fixture& test) {
	const auto page = test.page;
	const auto copy = test.copy;
	if (test.Serve({{page, 4, {1}}})) {
		return "a store on a page without GPU writes was served";
	}
	test.GpuFill(page, 0x1111);
	if (!test.GpuOwned(page)) {
		return "a GPU fill did not make its page GPU-dirty";
	}
	const auto tick = test.Tick();
	if (!test.Serve({{page + 8, 4, {0xaaaa}}, {page + 32, 32, {1, 2, 3, 4, 5, 6, 7, 8}}, {page + 36, 4, {99}}})) {
		return "stores on a page the GPU wrote were not served";
	}
	if (test.Tick() != tick) {
		return "serving a store submitted GPU work";
	}
	if (test.Memory(page + 8) != 0xaaaa || test.Memory(page + 36) != 99) {
		return "a served store did not reach the guest memory";
	}
	if (!test.GpuOwned(page) || test.buffers.IsRegionCpuDirty(page, Page)) {
		return "a served store gave away the page with the other GPU bytes";
	}
	std::array<uint32_t, Words> expected {};
	expected.fill(0x1111);
	expected[2] = 0xaaaa;
	for (uint32_t i = 0; i < 8; i++) {
		expected[8 + i] = i + 1;
	}
	expected[9] = 99;
	test.GpuCopy(copy, page);
	test.GpuFill(page, 0x2222);
	if (!test.Matches(copy, expected)) {
		return "a GPU copy after the stores did not see them between the older and newer GPU writes";
	}
	expected.fill(0x2222);
	if (!test.Matches(page, expected)) {
		return "a GPU write after the stores was lost";
	}

	test.GpuFill(page, 0x3333);
	for (uint32_t i = 0; i < Words; i += 8) {
		if (!test.Serve({{page + i * 4, 32, {i, i, i, i, i, i, i, i}}})) {
			return "a store over the last GPU bytes was not served";
		}
	}
	if (test.GpuOwned(page)) {
		return "a page without GPU bytes stayed GPU-dirty";
	}
	if (test.Serve({{page, 4, {1}}})) {
		return "a store on a page handed back was served";
	}

	const auto cross = test.page + Page - 4;
	test.GpuFill(page, 0x4444);
	if (test.Serve({{cross, 8, {1, 2}}}) || test.Serve({{page + 2, 4, {1}}}) || test.Serve({{page, 4, {1}}, {page + Page, 4, {1}}})) {
		return "a store across pages or off a dword was served";
	}

	uint32_t seed = 12345;
	const auto random = [&seed] { return seed = seed * 1664525u + 1013904223u, seed >> 8u; };
	expected.fill(0x4444);
	for (uint32_t round = 0; round < 600; round++) {
		const auto action = random() % 10;
		if (action == 0) {
			test.GpuFill(page, round);
			expected.fill(round);
		} else if (action == 1) {
			test.GpuCopy(copy, page);
			if (!test.Matches(copy, expected)) {
				return "a random run of stores and GPU writes gave the GPU wrong bytes";
			}
		} else if (action == 2) {
			if (!test.Matches(page, expected)) {
				return "a random run of stores and GPU writes gave the game wrong bytes";
			}
		} else {
			Store store {page, (random() & 1u) != 0 ? 4u : 32u, {}};
			const auto word = random() % (Words - 8);
			store.vaddr += word * 4;
			for (uint32_t i = 0; i < store.size / 4; i++) {
				store.data[i] = random();
			}
			if (test.GpuOwned(page)) {
				if (!test.Serve({store})) {
					return "a store in the random run was not served";
				}
			} else {
				(void)test.buffers.InvalidateFaultedPage(store.vaddr);
				if (!Libs::LibKernel::Memory::TryWriteBacking(store.vaddr, store.data.data(), store.size)) {
					return "could not write the guest memory";
				}
			}
			for (uint32_t i = 0; i < store.size / 4; i++) {
				expected[word + i] = store.data[i];
			}
		}
	}
	return nullptr;
}

int Run(GraphicContext& graphics, uint64_t address) {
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
	renderer.MapMemory(address, GuestBytes);
	Fixture test {renderer, gpu, scheduler, buffers, address + Page, address + 2 * Block + Page};
	gpu.SendCommandSync([&] { (void)buffers.ObtainBuffer(address, GuestBytes, false, false); });
	const auto* failure = CheckStores(test);
	gpu.SendCommandSync([&] {
		const auto last = scheduler.CurrentTick();
		scheduler.Wait(last);
		scheduler.WaitPriorityOperations(last);
		(void)buffers.DropFreedRange(address, GuestBytes, nullptr, nullptr);
	});
	renderer.ShutdownGpu();
	if (failure != nullptr) {
		std::fprintf(stderr, "kyty_shim_serve_guest_stores: FAILED: %s\n", failure);
		return 1;
	}
	return 0;
}

}

extern "C" int RunKytyServeGuestStoresTest() {
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(false, true)) {
		const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
		std::fprintf(stderr, "kyty_shim_serve_guest_stores: %s, no usable Vulkan device (%s)\n",
		             required ? "FAILED" : "skipped", unavailable);
		return required ? 1 : 77;
	}
	if (!gpu.graphics.CreateAllocator()) {
		std::fputs("kyty_shim_serve_guest_stores: FAILED: could not create the allocator\n", stderr);
		return 1;
	}
	void* guest = nullptr;
	if (sceKernelMapFlexibleMemory(&guest, GuestBytes + Block, CpuReadWrite, 0) != 0 || guest == nullptr) {
		std::fputs("kyty_shim_serve_guest_stores: FAILED: could not map guest backing\n", stderr);
		return 1;
	}
	const auto address  = reinterpret_cast<uint64_t>(guest);
	const auto failures = Run(gpu.graphics, (address + Block - 1) / Block * Block);
	if (sceKernelMunmap(address, GuestBytes + Block) != 0) {
		std::fputs("kyty_shim_serve_guest_stores: FAILED: could not unmap guest backing\n", stderr);
		return 1;
	}
	if (failures != 0) {
		return 1;
	}
	std::puts("kyty_shim_serve_guest_stores: ok");
	return 0;
}
