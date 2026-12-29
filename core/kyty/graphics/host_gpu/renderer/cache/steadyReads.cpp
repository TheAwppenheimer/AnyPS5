#include "graphics/host_gpu/renderer/cache/steadyReads.h"

#include "common/logging/log.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"

#include <cstdlib>
#include <cstring>
#include <fmt/format.h>

namespace Libs::Graphics {

namespace {

struct Stats {
	std::atomic<uint64_t> served {0};
	std::atomic<uint64_t> finished {0};
	std::atomic<uint64_t> full {0};
	std::atomic<uint64_t> checks {0};
	std::atomic<uint64_t> changed {0};
	std::atomic<uint64_t> total_changed {0};
	std::atomic<uint64_t> tables {0};
	std::atomic<uint64_t> table_checks {0};
	std::atomic<uint64_t> table_changed {0};
	std::atomic<uint64_t> table_total_changed {0};
};
Stats g_stats;

bool Enabled() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_STEADY_READS");
		return value == nullptr || value[0] != '0';
	}();
	return on;
}

bool TablesEnabled() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_STEADY_TABLES");
		return value == nullptr || value[0] != '0';
	}();
	return on;
}

bool ReadDword(uint64_t vaddr, uint32_t& value) {
	return (vaddr & 3u) == 0 && LibKernel::Memory::TryReadBacking(vaddr, &value, sizeof(value));
}

}

bool SteadyReads::Watches(uint64_t vaddr) const noexcept {
	if (!Enabled() || (vaddr & 3u) != 0 || GuestGpu::IsGpuThread() || GuestGpu::IsCommandProcessorThread()) {
		return false;
	}
	const auto& buffers = m_renderer.GetBufferCache();
	return buffers.MayBeGpuModified(vaddr, sizeof(uint32_t)) && !buffers.NoGpuBytesNow(vaddr, sizeof(uint32_t));
}

bool SteadyReads::Serve(uint64_t vaddr) noexcept {
	uint32_t value = 0;
	if (!Watches(vaddr) || CommandScheduler::InDeferredOperation() || !ReadDword(vaddr, value) ||
	    !m_table.Steady(vaddr, value)) {
		return false;
	}
	if (!m_renderer.OnlyBufferWrites(vaddr, sizeof(value))) {
		return false;
	}
	if (!m_renderer.GetBufferCache().GpuStillWrites(vaddr)) {
		g_stats.finished.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	if (!QueueCheck({.vaddr = vaddr})) {
		g_stats.full.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	g_stats.served.fetch_add(1, std::memory_order_relaxed);
	return true;
}

void SteadyReads::Note(uint64_t vaddr) noexcept {
	uint32_t value = 0;
	if (ReadDword(vaddr, value)) {
		(void)m_table.Observe(vaddr, value);
	}
}

bool SteadyReads::ServeTable(uint64_t vaddr, void* data, uint64_t size) noexcept {
	if (!TablesEnabled() || size == 0 || size > MaxTableBytes || !GuestGpu::IsGpuThread() ||
	    CommandScheduler::InDeferredOperation()) {
		return false;
	}
	{
		std::array<std::byte, MaxTableBytes> now;
		std::scoped_lock lock(m_tables_mutex);
		const auto it = m_tables.find(TableKey(vaddr, size));
		if (it == m_tables.end() || it->second.count < (SteadyTable::Proof << it->second.strikes)) {
			return false;
		}
		if (!LibKernel::Memory::TryReadBacking(vaddr, now.data(), size)) {
			return false;
		}
		if (std::memcmp(now.data(), it->second.bytes.data(), size) != 0) {
			it->second.count = 0;
			return false;
		}
		if (!m_renderer.OnlyBufferWrites(vaddr, size)) {
			return false;
		}
		std::memcpy(data, now.data(), size);
	}
	if (!QueueCheck({.vaddr = vaddr, .table = static_cast<uint32_t>(size)})) {
		return false;
	}
	g_stats.tables.fetch_add(1, std::memory_order_relaxed);
	return true;
}

void SteadyReads::NoteTable(uint64_t vaddr, const void* data, uint64_t size) noexcept {
	if (!TablesEnabled() || size == 0 || size > MaxTableBytes || !GuestGpu::IsGpuThread()) {
		return;
	}
	std::scoped_lock lock(m_tables_mutex);
	if (m_tables.size() >= MaxTables && !m_tables.contains(TableKey(vaddr, size))) {
		m_tables.clear();
	}
	auto& table = m_tables[TableKey(vaddr, size)];
	if (table.count != 0 && std::memcmp(table.bytes.data(), data, size) == 0) {
		table.count = std::min(table.count + 1, SteadyTable::MaxCount);
		return;
	}
	if (table.count >= (SteadyTable::Proof << table.strikes)) {
		table.strikes = std::min(table.strikes + 1, SteadyTable::MaxStrikes);
	}
	std::memcpy(table.bytes.data(), data, size);
	table.count = 1;
}

void SteadyReads::CheckTable(uint64_t vaddr, uint32_t size) {
	std::array<std::byte, MaxTableBytes> now;
	if (!m_renderer.ReadBackSteadyRange(vaddr, size) || !LibKernel::Memory::TryReadBacking(vaddr, now.data(), size)) {
		return;
	}
	g_stats.table_checks.fetch_add(1, std::memory_order_relaxed);
	std::scoped_lock lock(m_tables_mutex);
	const auto it = m_tables.find(TableKey(vaddr, size));
	if (it == m_tables.end() || it->second.count == 0 || std::memcmp(now.data(), it->second.bytes.data(), size) == 0) {
		return;
	}
	it->second.bytes   = now;
	it->second.count   = 1;
	it->second.strikes = std::min(it->second.strikes + 1, SteadyTable::MaxStrikes);
	g_stats.table_changed.fetch_add(1, std::memory_order_relaxed);
	g_stats.table_total_changed.fetch_add(1, std::memory_order_relaxed);
}

bool SteadyReads::QueueCheck(Check check) {
	{
		std::scoped_lock lock(m_mutex);
		if (m_stop) {
			return false;
		}
		if (std::find(m_checks.begin(), m_checks.end(), check) != m_checks.end()) {
			return true;
		}
		if (m_checks.size() >= MaxChecks) {
			return false;
		}
		m_checks.push_back(check);
		if (!m_thread.joinable()) {
			m_thread = std::thread([this] { Run(); });
		}
	}
	m_wake.notify_one();
	return true;
}

void SteadyReads::Run() {
	std::unique_lock lock(m_mutex);
	for (;;) {
		m_wake.wait(lock, [this] { return m_stop || !m_checks.empty(); });
		if (m_stop) {
			return;
		}
		const auto [vaddr, table] = m_checks.front();
		lock.unlock();
		uint32_t value = 0;
		if (table != 0) {
			CheckTable(vaddr, table);
		} else if (m_renderer.ReadBackSteadyDword(vaddr) && ReadDword(vaddr, value)) {
			g_stats.checks.fetch_add(1, std::memory_order_relaxed);
			if (m_table.Observe(vaddr, value)) {
				g_stats.changed.fetch_add(1, std::memory_order_relaxed);
				g_stats.total_changed.fetch_add(1, std::memory_order_relaxed);
			}
		}
		lock.lock();
		m_checks.pop_front();
		if (m_checks.empty()) {
			m_idle.notify_all();
		}
	}
}

void SteadyReads::WaitChecks() {
	std::unique_lock lock(m_mutex);
	m_idle.wait(lock, [this] { return m_stop || m_checks.empty(); });
}

void SteadyReads::Stop() {
	{
		std::scoped_lock lock(m_mutex);
		m_stop = true;
	}
	m_wake.notify_all();
	m_idle.notify_all();
	if (m_thread.joinable()) {
		m_thread.join();
	}
}

void SteadyReads::LogSummary() {
	const auto served   = g_stats.served.exchange(0, std::memory_order_relaxed);
	const auto finished = g_stats.finished.exchange(0, std::memory_order_relaxed);
	const auto full     = g_stats.full.exchange(0, std::memory_order_relaxed);
	const auto checks   = g_stats.checks.exchange(0, std::memory_order_relaxed);
	const auto changed  = g_stats.changed.exchange(0, std::memory_order_relaxed);
	const auto tables        = g_stats.tables.exchange(0, std::memory_order_relaxed);
	const auto table_checks  = g_stats.table_checks.exchange(0, std::memory_order_relaxed);
	const auto table_changed = g_stats.table_changed.exchange(0, std::memory_order_relaxed);
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-steady] table reads of the execution thread answered at once: {}; {} checked afterwards, {} had changed ({} "
	    "since the start)\n",
	    tables, table_checks, table_changed, g_stats.table_total_changed.load(std::memory_order_relaxed)));
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-steady] guest reads of steady values answered at once: {}; {} waited because the GPU work was finished, {} "
	    "because too many checks were waiting; {} checked afterwards, {} had changed ({} since the start)\n",
	    served, finished, full, checks, changed, g_stats.total_changed.load(std::memory_order_relaxed)));
}

}
