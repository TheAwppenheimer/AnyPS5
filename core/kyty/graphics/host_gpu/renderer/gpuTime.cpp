#include "graphics/host_gpu/renderer/gpuTime.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/liveTest.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fmt/format.h>
#include <limits>
#include <map>
#include <mutex>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::GpuTime {

namespace {

constexpr uint32_t PoolQueries = 65536;
constexpr size_t   SwitchAfter = PoolQueries / 2;
constexpr uint32_t Pools       = 6;
constexpr uint32_t MaxMarkers  = 4096;
constexpr size_t   TopRows     = 25;
constexpr auto     Window      = std::chrono::seconds(10);

enum class Kind : uint8_t { Start, Before, Draw, Dispatch, End };

struct Record {
	uint64_t a      = 0;
	uint64_t b      = 0;
	uint32_t marker = 0;
	Kind     kind   = Kind::Start;
};

struct Pool {
	vk::QueryPool       pool = nullptr;
	std::vector<Record> records;
	uint64_t            last_tick = 0;
	uint64_t            flips     = 0;
	uint64_t            dropped   = 0;
};

struct Key {
	uint64_t a    = 0;
	uint64_t b    = 0;
	Kind     kind = Kind::Draw;

	bool operator==(const Key& other) const noexcept {
		return a == other.a && b == other.b && kind == other.kind;
	}
};

struct KeyHash {
	size_t operator()(const Key& key) const noexcept {
		return static_cast<size_t>(key.a * 0x9e3779b97f4a7c15ull ^ (key.b + 0x632be59bd9b4e019ull) * 0xbf58476d1ce4e5b9ull ^
		                           static_cast<uint64_t>(key.kind));
	}
};

struct Row {
	uint64_t count = 0;
	uint64_t ticks = 0;
};

#if defined(KYTY_LIVE_TEST)
constexpr size_t IdleCount   = static_cast<size_t>(Idle::Count);
constexpr size_t SubmitNotes = 16384;

struct SubmitNote {
	uint64_t                       tick     = 0;
	int64_t                        enqueued = 0;
	int64_t                        queued   = 0;
	std::array<int64_t, IdleCount> waited {};
	const char*                    site = "-";
};

struct SubmitLog {
	std::array<SubmitNote, SubmitNotes> notes;
	std::array<int64_t, IdleCount>      waited {};
};

SubmitLog& GetSubmitLog() {
	static auto* log = new SubmitLog;
	return *log;
}

int64_t Clock() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct GapRow {
	uint64_t count     = 0;
	uint64_t work      = 0;
	double   total     = 0;
	double   execution = 0;
	double   recording = 0;

	void Add(double gap, double late, double record, uint64_t operations) {
		count++;
		work += operations;
		total += gap;
		execution += late;
		recording += record;
	}
};

struct OutsideRow {
	uint64_t                                   count = 0;
	uint64_t                                   ticks = 0;
	std::array<uint64_t, RecordedKinds::Count> kinds {};
};

constexpr std::array<double, 8> GapLengths {2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 3e6, 1e18};

struct GapTotals {
	GapRow                                all;
	std::array<double, IdleCount>         waited {};
	std::array<GapRow, GapLengths.size()> lengths {};
	std::map<std::string, GapRow>         sites;
	std::map<uint32_t, GapRow>            markers;
	std::map<uint32_t, OutsideRow>        outside;
};
#endif

struct Totals {
#if defined(KYTY_LIVE_TEST)
	GapTotals gaps;
#endif
	uint64_t draw_ticks     = 0;
	uint64_t dispatch_ticks = 0;
	uint64_t outside_ticks  = 0;
	uint64_t gap_ticks      = 0;
	uint64_t draws          = 0;
	uint64_t dispatches     = 0;
	uint64_t buffers        = 0;
	uint64_t timestamps     = 0;
	uint64_t flips          = 0;
	uint64_t dropped        = 0;
	uint64_t unread         = 0;
	uint64_t backwards      = 0;
	uint64_t pools          = 0;
	uint64_t readback_ns    = 0;
	std::unordered_map<Key, Row, KeyHash> shaders;
	std::unordered_map<uint32_t, Row>     markers;
};

#if defined(KYTY_LIVE_TEST)
struct FrameKey {
	uint64_t a          = 0;
	uint64_t b          = 0;
	uint64_t depth_view = 0;
	uint32_t marker     = 0;
	uint32_t width      = 0;
	uint32_t height     = 0;
	bool     draw       = false;

	bool operator==(const FrameKey&) const = default;
};

struct FrameKeyHash {
	size_t operator()(const FrameKey& key) const noexcept {
		uint64_t hash = key.a;
		for (const uint64_t part: {key.b, key.depth_view, static_cast<uint64_t>(key.marker) << 1u | (key.draw ? 1u : 0u),
		                           static_cast<uint64_t>(key.width) << 32u | key.height}) {
			hash = (hash ^ (hash >> 29u)) * 0xbf58476d1ce4e5b9ull + part;
		}
		return static_cast<size_t>(hash ^ (hash >> 32u));
	}
};

struct FrameRow {
	uint32_t count     = 0;
	uint32_t indirect  = 0;
	uint64_t instances = 0;
};

// While frame_log.on exists in the working directory, frame_log.txt gets the draws and dispatches of every flip.
struct FrameLog {
	std::unordered_map<FrameKey, FrameRow, FrameKeyHash> rows;
	std::FILE*                                           file    = nullptr;
	uint64_t                                             flip    = 0;
	uint32_t                                             markers = 0;
	bool                                                 on      = false;
};

FrameLog& GetFrameLog() {
	static auto* log = new FrameLog;
	return *log;
}
#endif

struct State {
	bool          init_done   = false;
	bool          usable      = false;
	vk::Device    device      = nullptr;
	vk::Semaphore semaphore   = nullptr;
	double        ns_per_tick = 1.0;
	uint64_t      valid_mask  = ~0ull;

	std::vector<Pool> pools;
	Pool*             current       = nullptr;
	uint32_t          marker        = 0;
	bool              lost          = false;
	uint64_t          pending_flips = 0;
	uint64_t          dropped       = 0;

	std::mutex                  mutex;
	std::condition_variable_any changed;
	std::deque<Pool*>           free;
	std::deque<Pool*>           closed;
	std::jthread                reader;

	std::mutex                                marker_mutex;
	std::unordered_map<std::string, uint32_t> marker_ids;
	std::vector<std::string>                  marker_names {"(none)", "(more names)"};
};

State& GetState() {
	static auto* state = new State;
	return *state;
}

std::string_view MarkerName(State& s, uint32_t id, std::string& storage) {
	std::scoped_lock lock(s.marker_mutex);
	storage = id < s.marker_names.size() ? s.marker_names[id] : std::string("(unknown)");
	return storage;
}

double Ms(const State& s, uint64_t ticks) {
	return static_cast<double>(ticks) * s.ns_per_tick / 1e6;
}

#if defined(KYTY_LIVE_TEST)
void PrintGaps(State& s, const GapTotals& gaps, double flips) {
	const auto ms   = [flips](double ns) { return ns / 1e6 / flips; };
	const auto line = [&](const std::string& what, const GapRow& row) {
		return fmt::format("[kyty-gpu-idle] {}: {:.1f} per flip, {:.2f} ms per flip: execution late {:.2f}, recording late {:.2f}, starting {:.2f}; {:.1f} draws and dispatches in the next buffer\n",
		                   what, static_cast<double>(row.count) / flips, ms(row.total), ms(row.execution), ms(row.recording),
		                   ms(row.total - row.execution - row.recording), static_cast<double>(row.work) / static_cast<double>(std::max<uint64_t>(row.count, 1)));
	};
	std::string text = line("all", gaps.all);
	text += fmt::format("[kyty-gpu-idle] while it was late the execution thread waited for the GPU {:.2f}, for the next operation {:.2f}, for host copies {:.2f} ms per flip\n",
	                    ms(gaps.waited[0]), ms(gaps.waited[1]), ms(gaps.waited[2]));
	for (size_t i = 0; i < gaps.lengths.size(); i++) {
		text += line(i + 1 < gaps.lengths.size() ? fmt::format("shorter than {:.0f} us", GapLengths[i] / 1e3) : std::string("longer"), gaps.lengths[i]);
	}
	for (const auto& [site, row]: gaps.sites) text += line("next buffer ended by " + site, row);
	std::vector<std::pair<uint32_t, GapRow>> markers(gaps.markers.begin(), gaps.markers.end());
	std::ranges::sort(markers, [](const auto& a, const auto& b) { return a.second.total > b.second.total; });
	std::string storage;
	for (size_t i = 0; i < std::min<size_t>(markers.size(), 14); i++) {
		text += line(fmt::format("next work \"{}\"", MarkerName(s, markers[i].first, storage)), markers[i].second);
	}
	std::vector<std::pair<uint32_t, OutsideRow>> outside(gaps.outside.begin(), gaps.outside.end());
	std::ranges::sort(outside, [](const auto& a, const auto& b) { return a.second.ticks > b.second.ticks; });
	for (size_t i = 0; i < std::min<size_t>(outside.size(), 24); i++) {
		const auto& row = outside[i].second;
		text += fmt::format("[kyty-gpu-outside] {:.2f} ms per flip, {:.1f} per flip, mean {:.1f} us:", Ms(s, row.ticks) / flips, static_cast<double>(row.count) / flips,
		                    Ms(s, row.ticks) * 1e3 / static_cast<double>(row.count));
		for (uint32_t kind = 0; kind < RecordedKinds::Count; kind++) {
			if (row.kinds[kind] != 0) text += fmt::format(" {} {:.1f}", RecordedKinds::Names[kind], static_cast<double>(row.kinds[kind]) / static_cast<double>(row.count));
		}
		text += "\n";
	}
	::Log::WriteToConsoleAndLog(text);
}
#endif

void Print(State& s, Totals& t, double seconds) {
	const uint64_t measured = t.draw_ticks + t.dispatch_ticks + t.outside_ticks;
	const double   flips    = static_cast<double>(std::max<uint64_t>(t.flips, 1));
	const double   total_ms = Ms(s, measured);
	const auto     share    = [&](uint64_t ticks) {
        return measured == 0 ? 0.0 : 100.0 * static_cast<double>(ticks) / static_cast<double>(measured);
	};
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-gpu-time] summary of the last {:.0f} s: {} flips; measured GPU time {:.1f} ms ({:.2f} ms per flip) in {} "
	    "command buffers: draws {:.2f} ms per flip ({:.0f} per flip), dispatches {:.2f} ms per flip ({:.0f} per flip), "
	    "outside draws and dispatches {:.2f} ms per flip ({:.1f} %: barriers, copies, clears, uploads, helper passes, "
	    "buffer ends); between command buffers {:.2f} ms per flip (not measured GPU time); {:.0f} timestamps per flip, "
	    "{} dropped, {} unread, {} backwards; {} pools read in {:.1f} ms\n",
	    seconds, t.flips, total_ms, total_ms / flips, t.buffers, Ms(s, t.draw_ticks) / flips,
	    static_cast<double>(t.draws) / flips, Ms(s, t.dispatch_ticks) / flips, static_cast<double>(t.dispatches) / flips,
	    Ms(s, t.outside_ticks) / flips, share(t.outside_ticks), Ms(s, t.gap_ticks) / flips,
	    static_cast<double>(t.timestamps) / flips, t.dropped, t.unread, t.backwards, t.pools,
	    static_cast<double>(t.readback_ns) / 1e6));

#if defined(KYTY_LIVE_TEST)
	PrintGaps(s, t.gaps, flips);
#endif

	std::vector<std::pair<Key, Row>> shaders(t.shaders.begin(), t.shaders.end());
	const auto by_time = [](const auto& x, const auto& y) { return x.second.ticks > y.second.ticks; };
	const auto top     = std::min(shaders.size(), TopRows);
	std::partial_sort(shaders.begin(), shaders.begin() + static_cast<ptrdiff_t>(top), shaders.end(), by_time);
	for (size_t i = 0; i < top; i++) {
		const auto& [key, row] = shaders[i];
		const auto  hashes = key.kind == Kind::Draw ? fmt::format("vs 0x{:016x} ps 0x{:016x}", key.a, key.b)
		                                            : fmt::format("cs 0x{:016x}", key.a);
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-gpu-time] shader {:2} {} {}: count {} ({:.1f} per flip), total {:.1f} ms ({:.2f} ms per flip), mean "
		    "{:.1f} us, share {:.1f} %\n",
		    i + 1, key.kind == Kind::Draw ? "draw" : "dispatch", hashes, row.count, static_cast<double>(row.count) / flips,
		    Ms(s, row.ticks), Ms(s, row.ticks) / flips, Ms(s, row.ticks) * 1000.0 / static_cast<double>(row.count),
		    share(row.ticks)));
	}

	const bool named = std::any_of(t.markers.begin(), t.markers.end(), [](const auto& row) { return row.first != 0; });
	if (!named) {
		::Log::WriteToConsoleAndLog("[kyty-gpu-time] markers: none of the timed work ran under a game debug marker\n");
		return;
	}
	std::vector<std::pair<uint32_t, Row>> markers(t.markers.begin(), t.markers.end());
	const auto marker_top = std::min(markers.size(), TopRows);
	std::partial_sort(markers.begin(), markers.begin() + static_cast<ptrdiff_t>(marker_top), markers.end(), by_time);
	std::string storage;
	for (size_t i = 0; i < marker_top; i++) {
		const auto& [id, row] = markers[i];
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-gpu-time] marker {:2} \"{}\": {} draws and dispatches ({:.1f} per flip), total {:.1f} ms ({:.2f} ms "
		    "per flip, with the work before each), share {:.1f} %\n",
		    i + 1, MarkerName(s, id, storage), row.count, static_cast<double>(row.count) / flips, Ms(s, row.ticks),
		    Ms(s, row.ticks) / flips, share(row.ticks)));
	}
}

struct Reader {
	Totals                                totals;
	std::vector<uint64_t>                 stamps;
	uint64_t                              last       = 0;
	bool                                  in_buffer  = false;
	bool                                  have_end   = false;
	std::chrono::steady_clock::time_point window_start = std::chrono::steady_clock::now();
#if defined(KYTY_LIVE_TEST)
	double offset = std::numeric_limits<double>::max(); // GPU clock minus CPU clock
#endif
};

#if defined(KYTY_LIVE_TEST)
void AddOutside(Totals& t, const Record& record, uint64_t delta) {
	std::array<uint8_t, 16> kinds {};
	std::memcpy(kinds.data(), &record.a, 8);
	std::memcpy(kinds.data() + 8, &record.b, 8);
	uint32_t mask = record.kind == Kind::End ? 1u << 31u : 0u;
	for (uint32_t kind = 0; kind < RecordedKinds::Count; kind++) mask |= kinds[kind] != 0 ? 1u << kind : 0u;
	auto& row = t.gaps.outside[mask];
	row.count++;
	row.ticks += delta;
	for (uint32_t kind = 0; kind < RecordedKinds::Count; kind++) row.kinds[kind] += kinds[kind];
}

// The clocks are compared with the command buffer that started soonest after the driver got it.
void FindOffset(State& s, Reader& r, const Pool& pool) {
	double offset = std::numeric_limits<double>::max();
	for (size_t i = 0; i < pool.records.size(); i++) {
		const auto& record = pool.records[i];
		if (record.kind != Kind::Start) continue;
		const auto& note = GetSubmitLog().notes[record.b % SubmitNotes];
		if (note.tick != record.b || note.queued == 0) continue;
		offset = std::min(offset, static_cast<double>(r.stamps[i] & s.valid_mask) * s.ns_per_tick - static_cast<double>(note.queued));
	}
	r.offset = std::min(offset, r.offset == std::numeric_limits<double>::max() ? r.offset : r.offset + 3e4);
}

void AddGap(State& s, Reader& r, const Pool& pool, size_t at, uint64_t stamp) {
	auto&       log   = GetSubmitLog();
	const auto  tick  = pool.records[at].b;
	const auto& note  = log.notes[tick % SubmitNotes];
	const auto& other = log.notes[(tick - 1) % SubmitNotes];
	if (note.tick != tick || other.tick + 1 != tick || r.offset == std::numeric_limits<double>::max()) return;
	const auto begin     = static_cast<double>(r.last) * s.ns_per_tick - r.offset;
	const auto end       = static_cast<double>(stamp) * s.ns_per_tick - r.offset;
	const auto enqueued  = std::clamp(static_cast<double>(note.enqueued), begin, end);
	const auto queued    = std::clamp(static_cast<double>(note.queued), enqueued, end);
	const auto execution = enqueued - begin;
	uint64_t   work      = 0;
	for (size_t i = at + 1; i < pool.records.size() && pool.records[i].kind != Kind::End; i++) {
		work += pool.records[i].kind == Kind::Draw || pool.records[i].kind == Kind::Dispatch ? 1u : 0u;
	}
	auto&      gaps = r.totals.gaps;
	const auto add  = [&](GapRow& row) { row.Add(end - begin, execution, queued - enqueued, work); };
	add(gaps.all);
	add(gaps.sites[note.site]);
	add(gaps.markers[at + 1 < pool.records.size() && pool.records[at + 1].kind == Kind::Before ? pool.records[at + 1].marker : 0u]);
	for (size_t i = 0; i < GapLengths.size(); i++) {
		if (end - begin < GapLengths[i]) {
			add(gaps.lengths[i]);
			break;
		}
	}
	const auto span = std::max(static_cast<double>(note.enqueued - other.enqueued), 1.0);
	for (size_t i = 0; i < IdleCount; i++) gaps.waited[i] += execution * std::clamp(static_cast<double>(note.waited[i] - other.waited[i]) / span, 0.0, 1.0);
}
#endif

void Process(State& s, Reader& r, const Pool& pool) {
	auto& t = r.totals;
	t.pools++;
	t.flips += pool.flips;
	t.dropped += pool.dropped;
	const auto count = static_cast<uint32_t>(pool.records.size());
	if (count == 0) {
		return;
	}
	const auto started = std::chrono::steady_clock::now();
	r.stamps.resize(count);
	const auto result = s.device.getQueryPoolResults(pool.pool, 0, count, count * sizeof(uint64_t), r.stamps.data(),
	                                                 sizeof(uint64_t), vk::QueryResultFlagBits::e64);
	if (result != vk::Result::eSuccess) {
		t.unread += count;
		r.in_buffer = false;
		r.have_end  = false;
		return;
	}
	t.timestamps += count;
#if defined(KYTY_LIVE_TEST)
	FindOffset(s, r, pool);
#endif
	for (uint32_t i = 0; i < count; i++) {
		const auto& record = pool.records[i];
		const auto  stamp  = r.stamps[i] & s.valid_mask;
		if (record.kind == Kind::Start) {
			if (r.have_end && record.a == 0 && stamp >= r.last) {
				t.gap_ticks += stamp - r.last;
#if defined(KYTY_LIVE_TEST)
				AddGap(s, r, pool, i, stamp);
#endif
			}
			t.buffers++;
			r.in_buffer = true;
			r.have_end  = false;
			r.last      = stamp;
			continue;
		}
		if (!r.in_buffer) {
			continue;
		}
		uint64_t delta = 0;
		if (stamp >= r.last) {
			delta = stamp - r.last;
		} else {
			t.backwards++;
		}
		r.last = stamp;
		switch (record.kind) {
			case Kind::Before: {
#if defined(KYTY_LIVE_TEST)
				AddOutside(t, record, delta);
#endif
				t.outside_ticks += delta;
				t.markers[record.marker].ticks += delta;
				break;
			}
			case Kind::Draw:
			case Kind::Dispatch: {
				auto& row = t.shaders[Key {record.a, record.b, record.kind}];
				row.count++;
				row.ticks += delta;
				auto& marker = t.markers[record.marker];
				marker.count++;
				marker.ticks += delta;
				if (record.kind == Kind::Draw) {
					t.draws++;
					t.draw_ticks += delta;
				} else {
					t.dispatches++;
					t.dispatch_ticks += delta;
				}
				break;
			}
			case Kind::End: {
#if defined(KYTY_LIVE_TEST)
				AddOutside(t, record, delta);
#endif
				t.outside_ticks += delta;
				r.in_buffer = false;
				r.have_end  = true;
				break;
			}
			case Kind::Start: break;
		}
	}
	t.readback_ns += static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
}

void ReaderThread(std::stop_token stop) {
	auto&  s = GetState();
	Reader r;
	for (;;) {
		Pool* pool = nullptr;
		{
			std::unique_lock lock(s.mutex);
			if (!s.changed.wait(lock, stop, [&] { return !s.closed.empty(); })) {
				return;
			}
			pool = s.closed.front();
		}
		for (;;) {
			uint64_t counter = 0;
			EXIT_NOT_IMPLEMENTED(s.device.getSemaphoreCounterValue(s.semaphore, &counter) != vk::Result::eSuccess);
			if (counter >= pool->last_tick) {
				break;
			}
			if (stop.stop_requested()) {
				return;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(2));
		}
		Process(s, r, *pool);
		{
			std::scoped_lock lock(s.mutex);
			s.closed.pop_front();
			s.free.push_back(pool);
		}
		const auto now = std::chrono::steady_clock::now();
		if (now - r.window_start >= Window) {
			Print(s, r.totals, std::chrono::duration<double>(now - r.window_start).count());
			r.totals       = {};
			r.window_start = now;
		}
	}
}

bool Init(State& s, CommandScheduler& scheduler) {
	if (s.init_done) {
		return s.usable;
	}
	s.init_done         = true;
	auto&      graphics = scheduler.Graphics();
	const auto families = graphics.physical_device.getQueueFamilyProperties();
	const uint32_t bits =
	    graphics.queue_family < families.size() ? families[graphics.queue_family].timestampValidBits : 0u;
	if (bits == 0) {
		::Log::WriteToConsoleAndLog("[kyty-gpu-time] off: the graphics queue family has no timestamps\n");
		return false;
	}
	s.pools.resize(Pools);
	for (auto& pool: s.pools) {
		vk::QueryPoolCreateInfo info {};
		info.queryType  = vk::QueryType::eTimestamp;
		info.queryCount = PoolQueries;
		if (graphics.device.createQueryPool(&info, nullptr, &pool.pool) != vk::Result::eSuccess) {
			::Log::WriteToConsoleAndLog("[kyty-gpu-time] off: a timestamp query pool cannot be created\n");
			return false;
		}
		pool.records.reserve(PoolQueries);
		s.free.push_back(&pool);
	}
	s.device      = graphics.device;
	s.semaphore   = scheduler.GetMasterSemaphore().Handle();
	s.ns_per_tick = graphics.physical_device_properties.limits.timestampPeriod;
	s.valid_mask  = bits >= 64u ? ~0ull : ((1ull << bits) - 1u);
	s.usable      = true;
	s.reader      = std::jthread([](std::stop_token stop) { ReaderThread(stop); });
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-gpu-time] on: a bottom-of-pipe timestamp at the start and end of each command buffer and before and after "
	    "each guest draw and dispatch, {} pools of {} queries, {:.3f} ns per tick, {} valid bits; a summary every {} s\n",
	    Pools, PoolQueries, s.ns_per_tick, bits, std::chrono::duration_cast<std::chrono::seconds>(Window).count()));
	return true;
}

void Mark(State& s, CommandBuffer& buffer, Kind kind, uint64_t a, uint64_t b) {
	auto* pool = s.current;
	if (pool == nullptr || pool->records.size() >= PoolQueries) {
		s.dropped++;
		s.lost = true;
		return;
	}
#if defined(KYTY_LIVE_TEST)
	if (kind == Kind::Before || kind == Kind::End) {
		a = b = 0;
		std::memcpy(&a, RecordedKinds::counts.data(), 8);
		std::memcpy(&b, RecordedKinds::counts.data() + 8, RecordedKinds::Count - 8);
	}
#endif
	const auto query  = static_cast<uint32_t>(pool->records.size());
	const auto handle = pool->pool;
	buffer.Handle().Custom([handle, query](vk::CommandBuffer command) {
		command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, handle, query);
	});
	pool->records.push_back({a, b, s.marker, kind});
#if defined(KYTY_LIVE_TEST)
	RecordedKinds::counts.fill(0);
#endif
}

void Close(State& s) {
	if (s.current == nullptr) {
		return;
	}
	s.current->dropped = std::exchange(s.dropped, 0);
	{
		std::scoped_lock lock(s.mutex);
		s.closed.push_back(s.current);
	}
	s.changed.notify_one();
	s.current = nullptr;
}

}

bool ReadSwitch() {
	const char*            value = std::getenv("KYTY_GPU_TIME");
	const std::string_view text {value == nullptr ? "" : value};
	if (!text.empty() && text != "0" && text != "1") {
		EXIT("invalid KYTY_GPU_TIME: %s (0 or 1)\n", value);
	}
	return text == "1";
}

void BeginBuffer(CommandScheduler& scheduler, CommandBuffer& buffer) {
	if (&scheduler.Context().GetCommandScheduler() != &scheduler) {
		return;
	}
	auto& s = GetState();
	if (!Init(s, scheduler)) {
		return;
	}
	if (s.current != nullptr && s.current->records.size() >= SwitchAfter) {
		Close(s);
	}
	if (s.current == nullptr) {
		{
			std::scoped_lock lock(s.mutex);
			if (!s.free.empty()) {
				s.current = s.free.front();
				s.free.pop_front();
			}
		}
		if (s.current == nullptr) {
			s.dropped++;
			s.lost = true;
			return;
		}
		s.current->records.clear();
		s.current->flips     = std::exchange(s.pending_flips, 0);
		s.current->last_tick = 0;
		s.current->dropped   = 0;
		const auto handle    = s.current->pool;
		buffer.Handle().Custom(
		    [handle](vk::CommandBuffer command) { command.resetQueryPool(handle, 0, PoolQueries); });
	}
	Mark(s, buffer, Kind::Start, std::exchange(s.lost, false) ? 1u : 0u, scheduler.CurrentTick());
}

void EndBuffer(CommandScheduler& scheduler, CommandBuffer& buffer) {
	auto& s = GetState();
	if (s.current == nullptr || &scheduler.Context().GetCommandScheduler() != &scheduler) {
		return;
	}
	buffer.EndRendering();
	Mark(s, buffer, Kind::End, 0, 0);
	s.current->last_tick = scheduler.CurrentTick();
}

void BeforeWork(CommandBuffer& buffer) {
	auto& s = GetState();
	if (s.current != nullptr) {
		Mark(s, buffer, Kind::Before, 0, 0);
	}
}

void AfterDraw(CommandBuffer& buffer, uint64_t vertex_hash, uint64_t pixel_hash) {
	auto& s = GetState();
	if (s.current != nullptr) {
		Mark(s, buffer, Kind::Draw, vertex_hash, pixel_hash);
	}
}

void AfterDispatch(CommandBuffer& buffer, uint64_t compute_hash) {
	auto& s = GetState();
#if defined(KYTY_LIVE_TEST)
	if (auto& log = GetFrameLog(); log.on) {
		log.rows[{compute_hash, 0, 0, s.marker, 0, 0, false}].count++;
	}
#endif
	if (s.current != nullptr) {
		Mark(s, buffer, Kind::Dispatch, compute_hash, 0);
	}
}

#if defined(KYTY_LIVE_TEST)
IdleScope::IdleScope(Idle what): m_start(Enabled() && GuestGpu::IsGpuThread() ? Clock() : 0), m_what(what) {}

IdleScope::~IdleScope() {
	if (m_start != 0) GetSubmitLog().waited[static_cast<size_t>(m_what)] += Clock() - m_start;
}

void NoteEnqueued(CommandScheduler& scheduler, uint64_t tick) {
	if (&scheduler.Context().GetCommandScheduler() != &scheduler) {
		return;
	}
	auto& log  = GetSubmitLog();
	auto& note = log.notes[tick % SubmitNotes];
	note       = {.tick = tick, .enqueued = Clock(), .queued = 0, .waited = log.waited, .site = std::exchange(t_flush_site, "-")};
}

void NoteQueued(uint64_t tick) {
	auto& note = GetSubmitLog().notes[tick % SubmitNotes];
	if (note.tick == tick) note.queued = Clock();
}

void NoteDraw(uint64_t vertex_hash, uint64_t pixel_hash, const DrawTarget& target) {
	auto& log = GetFrameLog();
	if (!log.on) {
		return;
	}
	auto& row = log.rows[{vertex_hash, pixel_hash, target.depth_view, GetState().marker, target.width, target.height, true}];
	row.count++;
	row.indirect += target.indirect ? 1u : 0u;
	row.instances += target.instances;
}

static void WriteFrameLog(State& s) {
	auto& log = GetFrameLog();
	log.flip++;
	if (log.on && log.file != nullptr) {
		{
			std::scoped_lock lock(s.marker_mutex);
			for (; log.markers < s.marker_names.size(); log.markers++) {
				std::fprintf(log.file, "M %u %s\n", log.markers, s.marker_names[log.markers].c_str());
			}
		}
		const auto now = std::chrono::duration_cast<std::chrono::microseconds>(
		                     std::chrono::system_clock::now().time_since_epoch()).count();
		std::fprintf(log.file, "F %llu %lld\n", static_cast<unsigned long long>(log.flip), static_cast<long long>(now));
		for (const auto& [key, row]: log.rows) {
			std::fprintf(log.file, "%c %u %016llx %016llx %llx %ux%u %u %u %llu\n", key.draw ? 'D' : 'C', key.marker,
			             static_cast<unsigned long long>(key.a), static_cast<unsigned long long>(key.b),
			             static_cast<unsigned long long>(key.depth_view), key.width, key.height, row.count, row.indirect,
			             static_cast<unsigned long long>(row.instances));
		}
	}
	log.rows.clear();
	std::error_code error;
	const bool      on = std::filesystem::exists("frame_log.on", error);
	if (on && log.file == nullptr) {
		log.file    = std::fopen("frame_log.txt", "wb");
		log.markers = 0;
	} else if (!on && log.file != nullptr) {
		std::fclose(log.file);
		log.file = nullptr;
	}
	log.on = on && log.file != nullptr;
	LiveTest::AtFlip(log.flip);
}
#endif

void NoteFlip() {
	auto& s = GetState();
#if defined(KYTY_LIVE_TEST)
	WriteFrameLog(s);
#endif
	if (s.current != nullptr) {
		s.current->flips++;
	} else {
		s.pending_flips++;
	}
}

uint32_t InternMarker(const char* text, size_t max_bytes) {
	const std::string name(text, strnlen(text, max_bytes));
	auto&             s = GetState();
	std::scoped_lock  lock(s.marker_mutex);
	if (const auto found = s.marker_ids.find(name); found != s.marker_ids.end()) {
		return found->second;
	}
	if (s.marker_names.size() >= MaxMarkers) {
		return 1;
	}
	const auto id = static_cast<uint32_t>(s.marker_names.size());
	s.marker_names.push_back(name.empty() ? std::string("(empty)") : name);
	s.marker_ids.emplace(name, id);
	return id;
}

void SetMarker(uint32_t marker) {
	GetState().marker = marker;
}

std::string CurrentMarkerText() {
	auto&       s = GetState();
	std::string storage;
	return std::string(MarkerName(s, s.marker, storage));
}

uint32_t CurrentMarker() {
	return GetState().marker;
}

void ReportUnfinished(uint64_t tick) {
	auto& s = GetState();
	if (!s.usable) {
		return;
	}
	for (auto& pool: s.pools) {
		const size_t count = std::min<size_t>(pool.records.size(), PoolQueries);
		for (size_t start = 0; start < count; start++) {
			if (pool.records[start].kind != Kind::Start || pool.records[start].b != tick) {
				continue;
			}
			size_t at = start;
			for (; at < count; at++) {
				std::array<uint64_t, 2> value {};
				(void)s.device.getQueryPoolResults(pool.pool, static_cast<uint32_t>(at), 1, sizeof(value), value.data(), sizeof(value),
				                                   vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWithAvailability);
				if (value[1] == 0 || (at > start && pool.records[at].kind == Kind::Start)) {
					break;
				}
			}
			std::string text = fmt::format("[kyty-gpu-time] unfinished tick {}: {} timestamps written, the next records are\n", tick, at - start);
			std::string storage;
			for (size_t i = at > start + 6 ? at - 6 : start; i < std::min(at + 12, count); i++) {
				const auto& record = pool.records[i];
				const char* kinds[] = {"start", "before", "draw", "dispatch", "end"};
				text += fmt::format("[kyty-gpu-time]   {} {} 0x{:016x} 0x{:016x} \"{}\"\n", i < at ? "done" : "open", kinds[static_cast<size_t>(record.kind)],
				                    record.a, record.b, MarkerName(s, record.marker, storage));
			}
			::Log::WriteToConsoleAndLog(text);
			std::fputs(text.c_str(), stderr);
			return;
		}
	}
	std::fprintf(stderr, "[kyty-gpu-time] unfinished tick %llu: no records\n", static_cast<unsigned long long>(tick));
}

}
