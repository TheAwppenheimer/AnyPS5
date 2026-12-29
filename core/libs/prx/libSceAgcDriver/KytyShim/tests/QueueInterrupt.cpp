// An Interrupt() of an SpscQueue must not get lost: the execution thread sleeps on its queue, and other threads hand it
// urgent work beside the queue and wait for the answer (GuestGpu::PostUrgentCommandSync and ExecutionThread).
#include "common/spscQueue.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t Callers = 3;
constexpr uint32_t Readers = 2;

struct alignas(64) Slot {
	std::atomic_uint64_t value {0};
};

Common::SpscQueue<uint64_t> g_queue(64);
Slot                        g_pending;
Slot                        g_asked[Callers];
Slot                        g_answered[Callers];
Slot                        g_arrived;
std::atomic_bool            g_finished {false};

void Consume() {
	for (;;) {
		if (g_pending.value.load(std::memory_order_relaxed) != 0) {
			g_pending.value.exchange(0, std::memory_order_seq_cst);
			for (uint32_t i = 0; i < Callers; i++) {
				g_answered[i].value.store(g_asked[i].value.load(std::memory_order_acquire), std::memory_order_release);
			}
		}
		if (!g_queue.TryPop() && !g_queue.Pop() && g_queue.IsStopped()) {
			return;
		}
	}
}

// In rounds: every caller asks once, and nobody asks again before all have their answer. Another interrupt would wake the
// consumer and hide the lost one.
void Call(uint32_t index, std::chrono::steady_clock::time_point end) {
	uint32_t random = 0x9e3779b9u * (index + 1);
	for (uint64_t round = 1;; round++) {
		if (index == 0 && (round & 255u) == 0 && std::chrono::steady_clock::now() >= end) {
			g_finished.store(true, std::memory_order_relaxed);
		}
		g_arrived.value.fetch_add(1, std::memory_order_acq_rel);
		while (g_arrived.value.load(std::memory_order_acquire) < round * Callers) {
			Common::SpinPause();
		}
		if (g_finished.load(std::memory_order_relaxed)) {
			return;
		}
		random = random * 1664525u + 1013904223u;
		for (volatile uint32_t delay = random >> 23u; delay != 0; delay = delay - 1) {
		}
		g_asked[index].value.store(round, std::memory_order_release);
		g_pending.value.fetch_add(1, std::memory_order_release);
		g_queue.Interrupt();
		std::chrono::steady_clock::time_point begin {};
		for (uint32_t spins = 1; g_answered[index].value.load(std::memory_order_acquire) < round; spins++) {
			Common::SpinPause();
			if ((spins & 0xffffu) != 0) {
				continue;
			}
			const auto now = std::chrono::steady_clock::now();
			if (begin == std::chrono::steady_clock::time_point {}) {
				begin = now;
			} else if (now - begin > std::chrono::seconds(2)) {
				std::printf("FAILED: the interrupt of caller %u was lost in round %llu\n", index,
				            static_cast<unsigned long long>(round));
				std::fflush(stdout);
				std::_Exit(1);
			}
		}
	}
}

}

int main(int argc, char** argv) {
	const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(argc > 1 ? std::atoi(argv[1]) : 5);

	std::thread              consumer(Consume);
	std::vector<std::thread> threads;
	// They only read the queue's flags: the consumer must fetch the line back before it can clear one, which leaves more
	// time for an interrupt in between.
	for (uint32_t i = 0; i < Readers; i++) {
		threads.emplace_back([] {
			while (!g_queue.IsStopped() && !g_finished.load(std::memory_order_relaxed)) {
			}
		});
	}
	for (uint32_t i = 0; i < Callers; i++) {
		threads.emplace_back(Call, i, end);
	}
	for (auto& thread: threads) {
		thread.join();
	}
	g_queue.Stop();
	consumer.join();
	std::printf("kyty_shim_queue_interrupt: ok (%llu rounds)\n", static_cast<unsigned long long>(g_answered[0].value.load()));
	return 0;
}
