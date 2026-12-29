#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"
#include "graphics/host_gpu/renderer/cache/steadyReads.h"
#include "graphics/host_gpu/pageManager.h"
#include "prx/libSceAgcDriver/KytyShim/src/FaultReplay.hpp"
#include "prx/libSceAgcDriver/KytyShim/src/Faults.hpp"
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#include "prx/libkernel/include/Api.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <thread>
#include <vector>

namespace {

using namespace Libs::Graphics;

constexpr uint64_t Page         = TRACKER_PAGE_SIZE;
constexpr uint64_t Block        = 0x10000;
constexpr uint64_t GuestBytes   = 4 * Block;
constexpr int      CpuReadWrite = 0x03;
constexpr uint32_t Words        = 64;
constexpr uint64_t CopyBytes    = 8u << 20u;
constexpr uint32_t Proof        = SteadyTable::Proof;

#ifdef _WIN32
LONG CALLBACK OnFault(EXCEPTION_POINTERS* exception) {
	return KytyShim::HandleHostFault(exception) ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}

// The two instructions the game waits on.
[[gnu::noinline]] uint32_t LoadMov(uint64_t address) {
	uint32_t value = 0;
	asm volatile("movl 0x30(%1), %0" : "=r"(value) : "r"(address - 0x30) : "memory");
	return value;
}

[[gnu::noinline, gnu::target("avx")]] uint32_t LoadVmovss(uint64_t address) {
	uint32_t value = 0;
	asm volatile("vmovss 0x44(%1,%2), %%xmm0\n vmovd %%xmm0, %0"
	             : "=r"(value) : "r"(address - 0x54), "r"(uint64_t {0x10}) : "xmm0", "memory");
	return value;
}

[[gnu::noinline]] uint64_t LoadQword(uint64_t address) {
	uint64_t value = 0;
	asm volatile("movq (%1), %0" : "=r"(value) : "r"(address) : "memory");
	return value;
}
#endif

struct Fixture {
	RenderContext&    renderer;
	GuestGpu&         gpu;
	CommandScheduler& scheduler;
	BufferCache&      buffers;
	uint64_t          page = 0;

	void GpuFill(uint64_t address, uint32_t value) {
		gpu.SendCommandSync([&] {
			(void)buffers.ObtainBuffer(address, Words * 4, true, false);
			buffers.FillBuffer(address, Words * 4, value, false);
			(void)buffers.CommitWriteTicks();
		});
	}
	void Finish() {
		gpu.SendCommandSync([&] {
			scheduler.Wait(scheduler.CurrentTick());
			scheduler.GetMasterSemaphore().Refresh();
		});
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
	void ReadBack(uint64_t address) {
		(void)renderer.HandleFault(PageFaultAccess::Read, address);
		renderer.GetSteadyReads().Note(address);
	}
	void Prove(uint64_t address, uint32_t value, uint32_t times) {
		for (uint32_t i = 0; i < times; i++) {
			GpuFill(page, value);
			ReadBack(address);
		}
	}
};

const char* CheckTable() {
	auto table = std::make_unique<SteadyTable>();
	const uint64_t address = 0x508eefdb00;
	for (uint32_t strikes = 0; strikes < 4; strikes++) {
		const auto value = 100 + strikes;
		if (table->Observe(address, value) != (strikes != 0)) {
			return "the table missed a changed value or saw one that was not there";
		}
		for (uint32_t i = 1; i < (Proof << strikes); i++) {
			if (table->Steady(address, value)) {
				return "a value was steady before its proof";
			}
			(void)table->Observe(address, value);
		}
		if (!table->Steady(address, value) || table->Steady(address, value + 1) || table->Steady(address + 4, value)) {
			return "the table gave the wrong answer about a proven value";
		}
	}
	for (uint32_t i = 0; i < 100000; i++) {
		(void)table->Observe(address + 0x1000, i);
		if (table->Steady(address + 0x1000, i)) {
			return "a value that changes each time was steady";
		}
	}
	return nullptr;
}

const char* CheckDecode() {
	struct Case {
		std::array<uint8_t, 8> code;
		bool                   load;
	};
	const Case cases[] = {
	    {{0x8b, 0x50, 0x30}, true},                   {{0xc5, 0xfa, 0x10, 0x44, 0x31, 0x44}, true},
	    {{0x44, 0x8b, 0x40, 0x10}, true},             {{0xf3, 0x0f, 0x10, 0x00}, true},
	    {{0xf3, 0x44, 0x0f, 0x10, 0x00}, true},       {{0xc4, 0xc1, 0x7a, 0x10, 0x00}, true},
	    {{0x48, 0x8b, 0x50, 0x30}, false},            {{0x66, 0x8b, 0x50, 0x30}, false},
	    {{0xc5, 0xf8, 0x10, 0x00}, false},            {{0xc5, 0xfb, 0x10, 0x00}, false},
	    {{0xf2, 0x0f, 0x10, 0x00}, false},            {{0x8a, 0x00}, false},
	    {{0x8b, 0xc0}, false},                        {{0xc5, 0xfa, 0x10, 0xc0}, false},
	    {{0x0f, 0x10, 0x00}, false},                  {{0xc5, 0xfa, 0x11, 0x00}, false},
	    {{0x03, 0x00}, false},                        {{0xf3, 0x8b, 0x00}, false}};
	for (const auto& test: cases) {
		if (KytyShim::FaultReplay::LoadsDword(test.code.data()) != test.load) {
			return "a load of one dword was not told from other instructions";
		}
	}
	return nullptr;
}

const char* CheckReads(Fixture& test, bool on) {
	auto&      steady = test.renderer.GetSteadyReads();
	const auto word   = test.page + 0x40;
	test.Prove(word, 7, Proof - 1);
	test.GpuFill(test.page, 7);
	if (steady.Serve(word)) {
		return "a read was answered before the value was proven";
	}
	test.ReadBack(word);
	test.GpuFill(test.page, 7);
	const auto tick = test.Tick();
	if (steady.Serve(word) != on) {
		return on ? "a proven value was not answered at once" : "the off switch does not work";
	}
	if (steady.Serve(word + 4)) {
		return "a dword without a proof was answered";
	}
	if (!on) {
		return nullptr;
	}
	if (test.Tick() != tick && std::getenv("KYTY_GPU_PIPELINE") == nullptr) {
		return "answering a read waited for the GPU";
	}
	steady.WaitChecks();
	if (steady.Serve(word)) {
		return "a dword the check had read back was still answered as GPU memory";
	}
	test.GpuFill(test.page, 7);
	test.Finish();
	if (steady.Serve(word)) {
		return "a read of finished GPU work was answered from older memory";
	}
	test.ReadBack(word);

	// the guest writes another value and the GPU writes the page afterwards
	(void)test.buffers.InvalidateFaultedPage(word);
	const uint32_t written = 5;
	(void)Libs::LibKernel::Memory::TryWriteBacking(word, &written, sizeof(written));
	test.GpuFill(test.page, 7);
	if (steady.Serve(word)) {
		return "a value the guest replaced was answered as steady";
	}
	test.ReadBack(word);

	// the GPU changes the value: the check finds it, and the next reads wait
	test.GpuFill(test.page, 9);
	if (!steady.Serve(word)) {
		return "a proven value was not answered after a guest write";
	}
	steady.WaitChecks();
	if (test.Memory(word) != 9) {
		return "the check did not bring the value the GPU wrote";
	}
	test.Prove(word, 9, 2 * Proof - 2);
	test.GpuFill(test.page, 9);
	if (steady.Serve(word)) {
		return "a value that had changed was trusted again too early";
	}
	test.ReadBack(word);
	test.GpuFill(test.page, 9);
	if (!steady.Serve(word)) {
		return "a value was not trusted again after the longer proof";
	}
	steady.WaitChecks();
	return nullptr;
}

const char* CheckInstructions(Fixture& test, bool on) {
#ifdef _WIN32
	const auto mov    = test.page + 0x80;
	const auto vmovss = test.page + 0x90;
	for (uint32_t i = 0; i < 3 * Proof; i++) {
		test.GpuFill(test.page, 0xff7fffff);
		if (LoadMov(mov) != 0xff7fffff) {
			return "a mov on GPU memory read a wrong value";
		}
		test.GpuFill(test.page, 0xff7fffff);
		if (LoadVmovss(vmovss) != 0xff7fffff) {
			return "a vmovss on GPU memory read a wrong value";
		}
		test.renderer.GetSteadyReads().WaitChecks();
	}
	test.GpuFill(test.page, 0x1234);
	const auto stale = LoadMov(mov);
	if (stale != (on ? 0xff7fffff : 0x1234)) {
		return on ? "a proven mov waited for the GPU" : "a mov was answered early with the switch off";
	}
	test.renderer.GetSteadyReads().WaitChecks();
	if (LoadMov(mov) != 0x1234) {
		return "a mov after the check read the old value";
	}
	for (uint32_t i = 0; i < 2 * Proof; i++) {
		test.GpuFill(test.page, i);
		if (LoadMov(mov) != i || LoadQword(mov) != (uint64_t {i} << 32u | i)) {
			return "a value that changes each time was read wrongly";
		}
	}
#endif
	return nullptr;
}

const char* CheckUnmap(Fixture& test, uint64_t address) {
	auto&      steady = test.renderer.GetSteadyReads();
	const auto word   = test.page + 0x20;
	test.Prove(word, 3, 4 * Proof);
	uint32_t served = 0;
	for (uint32_t i = 0; i < 100; i++) {
		test.GpuFill(test.page, 3);
		served += steady.Serve(word) ? 1u : 0u;
		if (i % 3 == 0) {
			std::this_thread::sleep_for(std::chrono::microseconds(i * 5));
		}
		test.renderer.UnmapMemory(address, GuestBytes);
		if (test.renderer.ReadBackSteadyDword(word)) {
			return "a check read memory the game had freed";
		}
		test.renderer.MapMemory(address, GuestBytes);
	}
	steady.WaitChecks();
	return served == 0 ? "no read was answered in the freed memory rounds" : nullptr;
}

// What the execution thread reads from shader tables.
const char* CheckTables(Fixture& test, bool on) {
	auto&      steady = test.renderer.GetSteadyReads();
	const auto word   = test.page + 0xc0;
	const auto read   = [&] {
		std::array<uint32_t, 3> values {};
		bool                    ok = false;
		test.gpu.SendCommandSync([&] { ok = Libs::LibKernel::Memory::TryReadBufferBacking(word, values.data(), sizeof(values)); });
		return ok && values[0] == values[1] && values[1] == values[2] ? values[0] : 0xdeadbeef;
	};
	const auto serve = [&](uint32_t& value) {
		std::array<uint32_t, 3> values {};
		bool                    served = false;
		test.gpu.SendCommandSync([&] { served = steady.ServeTable(word, values.data(), sizeof(values)); });
		value = values[2];
		return served;
	};
	const auto prove = [&](uint32_t value, uint32_t times) {
		for (uint32_t i = 0; i < times; i++) {
			test.GpuFill(test.page, value);
			if (read() != value) return false;
		}
		return true;
	};
	uint32_t value = 0;
	if (!prove(7, Proof - 1)) return "a table read gave a wrong value";
	test.GpuFill(test.page, 7);
	if (serve(value)) return "a table was answered before its proof";
	if (read() != 7) return "a table read gave a wrong value";
	test.GpuFill(test.page, 7);
	if (serve(value) != on) return on ? "a proven table was not answered at once" : "the off switch of the tables does not work";
	if (!on) return nullptr;
	if (value != 7) return "a proven table was answered with a wrong value";
	steady.WaitChecks();

	// the guest replaces the bytes: the next read waits, and the proof starts again
	(void)test.buffers.InvalidateFaultedPage(word);
	const uint32_t written[3] = {5, 5, 5};
	(void)Libs::LibKernel::Memory::TryWriteBacking(word, written, sizeof(written));
	test.GpuFill(test.page, 7);
	if (serve(value)) return "a table the guest replaced was answered as steady";
	if (read() != 7) return "a table read after a guest write gave a wrong value";
	if (!prove(7, Proof - 1)) return "a table read gave a wrong value";

	// the GPU changes the bytes: the check finds it
	test.GpuFill(test.page, 9);
	if (!serve(value) || value != 7) return "a table was not trusted again after a guest write";
	steady.WaitChecks();
	if (test.Memory(word) != 9) return "the check did not bring the table the GPU wrote";
	if (!prove(9, 2 * Proof - 2)) return "a table read after a change gave a wrong value";
	test.GpuFill(test.page, 9);
	if (serve(value)) return "a table that had changed was trusted again too early";
	if (!prove(9, 1)) return "a table read after a change gave a wrong value";
	test.GpuFill(test.page, 9);
	if (!serve(value) || value != 9) return "a table was not trusted again after the longer proof";
	steady.WaitChecks();

	// a proven table that starts to change is answered with its old bytes until the check has run, and never after it
	test.GpuFill(test.page, 1000);
	if (read() != 9) return "a proven table waited for the GPU";
	steady.WaitChecks();
	if (read() != 1000) return "a table read after the check gave the old bytes";
	for (uint32_t i = 0; i < 3 * Proof; i++) {
		if (!prove(i, 1)) return "a table that changes each time was read wrongly";
	}
	return nullptr;
}

// Once the game sees a label it may write to the memory of earlier draws, so the copies must have read it by then. Without
// a label the same writes may reach the copies, which shows that the check would notice.
const char* CheckLabelAfterCopies(Fixture& test, CommandProcessor& processor, uint64_t source) {
	const auto target = source + CopyBytes;
	const auto label  = test.page + Block;
	uint32_t   torn[2] = {0, 0};
	bool       late    = false;
	std::vector<uint32_t> words(CopyBytes / 4), overwritten(CopyBytes / 4, 0xffffffffu), back(CopyBytes / 4);
	for (uint32_t round = 1; round <= 24; round++) {
		const bool with_label = round % 2 == 0;
		std::fill(words.begin(), words.end(), round);
		(void)test.renderer.InvalidateMemory(source, CopyBytes);
		if (!Libs::LibKernel::Memory::TryWriteBacking(source, words.data(), CopyBytes)) return "the copy source has no backing";
		bool read = false;
		test.gpu.SendCommandSync([&] {
			test.buffers.FillBuffer(target, CopyBytes, 0, false);
			(void)test.buffers.ObtainBuffer(target, CopyBytes, true, false);
			(void)test.buffers.CommitWriteTicks();
			(void)test.buffers.ObtainBuffer(source, CopyBytes, false, false);
			if (with_label) {
				processor.ReleaseMem(2, 0, reinterpret_cast<void*>(label), round, 0, false);
				late |= test.Memory(label) != round;
			}
			(void)Libs::LibKernel::Memory::TryWriteBacking(source, overwritten.data(), CopyBytes);
			test.buffers.CopyBuffer(target, source, CopyBytes, false, false);
			(void)test.buffers.CommitWriteTicks();
			test.buffers.ReadMemory(target, CopyBytes);
			read = Libs::LibKernel::Memory::TryReadBacking(target, back.data(), CopyBytes);
		});
		if (!read) return "the copy target has no backing";
		if (std::any_of(back.begin(), back.end(), [&](uint32_t value) { return value != round && value != 0xffffffffu; }))
			return "a copy brought bytes that were never written";
		torn[with_label ? 1 : 0] += std::find(back.begin(), back.end(), 0xffffffffu) != back.end() ? 1u : 0u;
	}
	std::printf("kyty_shim_steady_reads: copies overtaken by a later write: %u of 12 without a label, %u of 12 with one\n", torn[0], torn[1]);
	if (late) return "a label was not written at once";
	return torn[1] != 0 ? "a label was visible before the copies had read the memory" : nullptr;
}

const char* CheckAll(Fixture& test, uint64_t address, bool on) {
	const auto first = [](std::initializer_list<const char*> results) -> const char* {
		for (const auto* result: results) {
			if (result != nullptr) return result;
		}
		return nullptr;
	};
	if (const auto* failure = first({CheckTable(), CheckDecode()})) return failure;
	if (const auto* failure = CheckReads(test, on)) return failure;
	if (const auto* failure = CheckInstructions(test, on)) return failure;
	const auto* tables = std::getenv("KYTY_STEADY_TABLES");
	if (const auto* failure = CheckTables(test, tables == nullptr || tables[0] != '0')) return failure;
	return on ? CheckUnmap(test, address) : nullptr;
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
	renderer.MapMemory(address, GuestBytes);
	Fixture test {renderer, gpu, scheduler, buffers, address + Page};
	gpu.SendCommandSync([&] { (void)buffers.ObtainBuffer(address, GuestBytes, false, false); });
	Libs::LibKernel::Memory::InstallGpuResources(&renderer);
	KytyShim::InstallFaultChain();
#ifdef _WIN32
	void* handler = AddVectoredExceptionHandler(1, &OnFault);
#endif
	renderer.MapMemory(address + GuestBytes, 2 * CopyBytes);
	const auto* failure = CheckLabelAfterCopies(test, producer, address + GuestBytes);
	if (failure == nullptr) failure = CheckAll(test, address, on);
	renderer.GetSteadyReads().Stop();
#ifdef _WIN32
	RemoveVectoredExceptionHandler(handler);
#endif
	KytyShim::RemoveFaultChain();
	Libs::LibKernel::Memory::InstallGpuResources(nullptr);
	gpu.SendCommandSync([&] {
		const auto last = scheduler.CurrentTick();
		scheduler.Wait(last);
		scheduler.WaitPriorityOperations(last);
		(void)buffers.DropFreedRange(address, GuestBytes + 2 * CopyBytes, nullptr, nullptr);
	});
	renderer.ShutdownGpu();
	if (failure != nullptr) {
		std::fprintf(stderr, "kyty_shim_steady_reads: FAILED: %s\n", failure);
		return 1;
	}
	return 0;
}

}

extern "C" int RunKytySteadyReadsTest() {
	const auto* setting = std::getenv("KYTY_STEADY_READS");
	const bool  on      = setting == nullptr || setting[0] != '0';
	Common::InitializeThreads();
	Config::Initialize();
	Config::Load(Config::ConfigOptions {});
	KytyShimTests::TestVulkanDevice gpu;
	if (const auto* unavailable = gpu.Initialize(false, true)) {
		const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
		std::fprintf(stderr, "kyty_shim_steady_reads: %s, no usable Vulkan device (%s)\n",
		             required ? "FAILED" : "skipped", unavailable);
		return required ? 1 : 77;
	}
	if (!gpu.graphics.CreateAllocator()) {
		std::fputs("kyty_shim_steady_reads: FAILED: could not create the allocator\n", stderr);
		return 1;
	}
	void* guest = nullptr;
	if (sceKernelMapFlexibleMemory(&guest, GuestBytes + 2 * CopyBytes + Block, CpuReadWrite, 0) != 0 || guest == nullptr) {
		std::fputs("kyty_shim_steady_reads: FAILED: could not map guest backing\n", stderr);
		return 1;
	}
	const auto address  = reinterpret_cast<uint64_t>(guest);
	const auto failures = Run(gpu.graphics, (address + Block - 1) / Block * Block, on);
	if (sceKernelMunmap(address, GuestBytes + 2 * CopyBytes + Block) != 0) {
		std::fputs("kyty_shim_steady_reads: FAILED: could not unmap guest backing\n", stderr);
		return 1;
	}
	if (failures != 0) {
		return 1;
	}
	std::printf("kyty_shim_steady_reads: ok (%s)\n", on ? "on" : "off");
	return 0;
}
