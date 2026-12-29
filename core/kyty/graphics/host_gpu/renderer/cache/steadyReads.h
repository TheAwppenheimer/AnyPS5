#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_STEADYREADS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_STEADYREADS_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace Libs::Graphics {

class RenderContext;

// Which dwords kept their value through many readbacks. A dword that changed needs twice as many as before.
class SteadyTable {
public:
	static constexpr uint32_t Proof      = 32;
	static constexpr uint32_t MaxCount   = 4095;
	static constexpr uint32_t MaxStrikes = 7;

	// Notes the value a readback left; true if it differs from the one noted before.
	bool Observe(uint64_t vaddr, uint32_t value) noexcept {
		auto& entry = m_entries[Index(vaddr)];
		auto  old   = entry.load(std::memory_order_relaxed);
		for (;;) {
			auto state   = Unpack(old);
			bool changed = false;
			if (state.tag != Tag(vaddr)) {
				if (state.count > 1) {
					state.count--;
				} else {
					state = {.value = value, .tag = Tag(vaddr), .strikes = 0, .count = 1};
				}
			} else if (state.count != 0 && state.value != value) {
				changed       = true;
				state.value   = value;
				state.count   = 1;
				state.strikes = std::min(state.strikes + 1, MaxStrikes);
			} else {
				state.value = value;
				state.count = std::min(state.count + 1, MaxCount);
				if (state.count == MaxCount && state.strikes != 0) {
					state.strikes--;
					state.count = 1;
				}
			}
			if (entry.compare_exchange_weak(old, Pack(state), std::memory_order_relaxed)) {
				return changed;
			}
		}
	}

	[[nodiscard]] bool Steady(uint64_t vaddr, uint32_t value) const noexcept {
		const auto state = Unpack(m_entries[Index(vaddr)].load(std::memory_order_relaxed));
		return state.tag == Tag(vaddr) && state.value == value && state.count >= (Proof << state.strikes);
	}

private:
	struct State {
		uint32_t value   = 0;
		uint32_t tag     = 0;
		uint32_t strikes = 0;
		uint32_t count   = 0;
	};
	static constexpr size_t   Entries = 8192;
	static constexpr uint64_t Mix(uint64_t vaddr) noexcept { return (vaddr >> 2u) * 0x9E3779B97F4A7C15ull; }
	static constexpr size_t   Index(uint64_t vaddr) noexcept { return static_cast<size_t>(Mix(vaddr) >> 51u); }
	static constexpr uint32_t Tag(uint64_t vaddr) noexcept { return static_cast<uint32_t>(Mix(vaddr) >> 34u) & 0x1ffffu; }
	static constexpr uint64_t Pack(const State& state) noexcept {
		return uint64_t {state.value} << 32u | uint64_t {state.tag} << 15u | uint64_t {state.strikes} << 12u | state.count;
	}
	static constexpr State Unpack(uint64_t packed) noexcept {
		return {.value   = static_cast<uint32_t>(packed >> 32u),
		        .tag     = static_cast<uint32_t>(packed >> 15u) & 0x1ffffu,
		        .strikes = static_cast<uint32_t>(packed >> 12u) & 7u,
		        .count   = static_cast<uint32_t>(packed) & 0xfffu};
	}
	std::array<std::atomic<uint64_t>, Entries> m_entries {};
};

// Answers a guest read of a steady dword from the guest memory while the GPU still works on it, and reads the dword
// back on a thread of its own afterwards.
class SteadyReads {
public:
	explicit SteadyReads(RenderContext& renderer): m_renderer(renderer) {}
	~SteadyReads() { Stop(); }
	SteadyReads(const SteadyReads&)            = delete;
	SteadyReads& operator=(const SteadyReads&) = delete;

	[[nodiscard]] bool Serve(uint64_t vaddr) noexcept;
	// Whether a readback of this dword would say what the GPU left there; Note takes the value after it.
	[[nodiscard]] bool Watches(uint64_t vaddr) const noexcept;
	void               Note(uint64_t vaddr) noexcept;
	// The same for the execution thread, which reads shader tables: a small range that kept its bytes through as many
	// readbacks is read from the guest memory, and read back afterwards. NoteTable takes what a waiting read returned.
	[[nodiscard]] bool ServeTable(uint64_t vaddr, void* data, uint64_t size) noexcept;
	void               NoteTable(uint64_t vaddr, const void* data, uint64_t size) noexcept;
	void               WaitChecks();
	void               Stop();
	static void        LogSummary();

private:
	static constexpr size_t MaxChecks = 64;
	static constexpr size_t MaxTableBytes = 64;
	static constexpr size_t MaxTables     = 4096;
	struct Check {
		uint64_t vaddr = 0;
		uint32_t table = 0;
		bool     operator==(const Check&) const = default;
	};
	struct Table {
		std::array<std::byte, MaxTableBytes> bytes {};
		uint32_t                             count   = 0;
		uint32_t                             strikes = 0;
	};
	[[nodiscard]] static constexpr uint64_t TableKey(uint64_t vaddr, uint64_t size) noexcept { return vaddr << 7u | size; }
	[[nodiscard]] bool      QueueCheck(Check check);
	void                    CheckTable(uint64_t vaddr, uint32_t size);
	void                    Run();

	RenderContext&          m_renderer;
	SteadyTable             m_table;
	std::mutex              m_mutex;
	std::condition_variable m_wake;
	std::condition_variable m_idle;
	std::deque<Check>       m_checks;
	std::mutex              m_tables_mutex;
	std::unordered_map<uint64_t, Table> m_tables;
	std::thread             m_thread;
	bool                    m_stop = false;
};

}

#endif
