#include "graphics/host_gpu/renderer/liveTest.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/lodStatsReport.h"

#if defined(KYTY_LIVE_TEST)

#include "common/logging/log.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/checkOutputs.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/gpuTime.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/rayTracing.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fmt/format.h>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::LiveTest {

namespace {

constexpr uint64_t PartAlign       = 256;
constexpr uint64_t InFlightAtMost  = uint64_t {1} << 30u;
constexpr uint64_t PoolAtMost      = uint64_t {256} << 20u;
constexpr uint64_t DataFileAtMost  = uint64_t {24} << 30u;
constexpr uint32_t SameAsLast      = 1u;
constexpr uint32_t Truncated       = 2u;
constexpr const char* RulesName    = "live.txt";

enum class RuleKind : uint8_t { SkipCompute, SkipVertex, SkipPixel, SkipMarker, SkipTarget, DumpCompute, DumpPixel, Pairs };

struct Rule {
	std::string dump_marker;
	RuleKind kind        = RuleKind::SkipCompute;
	uint64_t hash        = 0;
	uint32_t marker      = 0;
	uint32_t width       = 0;
	uint32_t height      = 0;
	uint32_t nth         = 0;
	uint32_t seen        = 0;
	uint64_t bytes       = 0;
	uint64_t image_bytes = 0;
	uint32_t frames      = 0;
	uint32_t rows        = 0;
};

enum class DataKind : uint32_t { Text, BufferBefore, BufferAfter, Image, Picture, ImageAfter };

struct DataHeader {
	std::array<char, 4> magic {'L', 'I', 'V', 'E'};
	DataKind            kind      = DataKind::Text;
	uint64_t            flip      = 0;
	uint64_t            hash      = 0;
	uint32_t            nth       = 0;
	uint32_t            index     = 0;
	uint64_t            address   = 0;
	uint64_t            full_size = 0;
	uint32_t            flags     = 0;
	uint32_t            format    = 0;
	uint32_t            width     = 0;
	uint32_t            height    = 0;
	uint32_t            extra0    = 0;
	uint32_t            extra1    = 0;
	uint64_t            bytes     = 0;
};
static_assert(sizeof(DataHeader) == 80);

struct Part {
	DataHeader header;
	uint64_t   at = 0;
};

struct Files {
	std::mutex                         mutex;
	std::FILE*                         log         = nullptr;
	std::FILE*                         data        = nullptr;
	bool                               log_opened  = false;
	bool                               data_opened = false;
	uint64_t                           data_bytes  = 0;
	std::vector<std::shared_ptr<Buffer>> pool;
	uint64_t                           pool_bytes = 0;
	std::map<std::tuple<uint32_t, uint64_t, uint32_t, uint32_t>, uint64_t> last;
};

struct State {
	std::vector<Rule>               rules;
	std::string                     contents;
	bool                            present = false;
	uint32_t                        picture_step = 0;
	uint32_t                        stage_step   = 0;
	std::array<uint64_t, 3>         users {};
	uint64_t                        users_frames = 0;
	uint64_t                        users_flip   = 0;
	uint32_t                        users_nth    = 0;
	std::string                     draws_marker;
	uint64_t                        draws_frames = 0;
	uint64_t                        draws_flip   = 0;
	uint32_t                        draws_nth    = 0;
	Rule                            draws_rule;
	uint64_t                        trace_from   = 0;
	uint64_t                        trace_bytes  = 0;
	Rule                            users_rule;
	uint64_t                        stage_draw   = 0;
	bool                            stage_light  = false;
	std::vector<uint64_t>           stage_shaders;
	uint64_t                        stage_frames = 0;
	uint64_t                        stage_flip   = 0;
	uint32_t                        stage_nth    = 0;
	uint32_t                        stage_marker = UINT32_MAX;
	std::vector<uint32_t>           stage_named;
	uint64_t                        skipped_draws      = 0;
	uint64_t                        skipped_dispatches = 0;
	Rule*                           dumping = nullptr;
	uint32_t                        dumping_nth = 0;
};

std::atomic<bool>     g_active {false};
std::atomic<bool>     g_ordered {false};
std::atomic<bool>     g_finish {false};
std::atomic<bool>     g_shared_stencil {false};
std::atomic<bool>     g_plane_log {false};
std::atomic<bool>     g_texture_list {false};
std::atomic<bool>     g_image_list {false};
std::atomic<uint64_t> g_watch_begin {0};
std::atomic<uint64_t> g_watch_end {0};
std::atomic<bool>     g_reload {false};
std::atomic<bool>     g_waits {false};
std::atomic<bool>     g_residency {false};
std::atomic<bool>     g_memory {false};
std::mutex            g_memory_mutex;
std::vector<std::pair<uint64_t, uint64_t>> g_memory_ranges;
std::atomic<bool>     g_serial {false};
std::atomic<bool>     g_parallel {false};
std::atomic<uint64_t> g_gc_pressure {0};
std::atomic<uint64_t> g_gc_critical {0};
std::atomic<uint32_t> g_split {0};
std::atomic<bool> g_nodlss {false};
std::atomic<bool> g_bothdlss {false};
std::atomic<uint64_t> g_flip {0};
std::atomic<uint64_t> g_in_flight {0};
std::atomic<uint64_t> g_dropped {0};

State& GetState() {
	static auto* state = new State;
	return *state;
}

std::shared_ptr<Files>& GetFiles() {
	static auto* files = new std::shared_ptr<Files>(std::make_shared<Files>());
	return *files;
}

int64_t NowUs() {
	return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch())
	    .count();
}

uint64_t ContentHash(std::span<const uint8_t> bytes) {
	uint64_t value = 0xcbf29ce484222325ull;
	while (bytes.size() >= sizeof(uint64_t)) {
		uint64_t word = 0;
		std::memcpy(&word, bytes.data(), sizeof(word));
		value = (value ^ word) * 0x100000001b3ull;
		value ^= value >> 32u;
		bytes = bytes.subspan(sizeof(word));
	}
	for (const auto byte: bytes) value = (value ^ byte) * 0x100000001b3ull;
	return value;
}

void Log(const std::string& line) {
	auto& files = *GetFiles();
	std::scoped_lock lock(files.mutex);
	if (files.log == nullptr) {
		files.log        = std::fopen("live_log.txt", files.log_opened ? "ab" : "wb");
		files.log_opened = true;
	}
	if (files.log != nullptr) {
		std::fwrite(line.data(), 1, line.size(), files.log);
		std::fflush(files.log);
	}
}

void WriteData(Files& files, DataHeader header, std::span<const uint8_t> bytes) {
	const auto content = ContentHash(bytes);
	const auto place   = std::tuple {static_cast<uint32_t>(header.kind), header.hash, header.nth, header.index};
	const auto found   = files.last.find(place);
	if (found != files.last.end() && found->second == content && header.kind != DataKind::Picture) {
		header.flags |= SameAsLast;
		bytes = {};
	} else {
		files.last[place] = content;
	}
	header.bytes = bytes.size();
	if (files.data == nullptr) {
		files.data        = std::fopen("live_data.bin", files.data_opened ? "ab" : "wb");
		files.data_opened = true;
	}
	if (files.data == nullptr || files.data_bytes + sizeof(header) + bytes.size() > DataFileAtMost) {
		g_dropped.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	std::fwrite(&header, 1, sizeof(header), files.data);
	std::fwrite(bytes.data(), 1, bytes.size(), files.data);
	files.data_bytes += sizeof(header) + bytes.size();
}

void CloseFiles() {
	auto& files = *GetFiles();
	std::scoped_lock lock(files.mutex);
	for (auto* file: {&files.log, &files.data}) {
		if (*file != nullptr) {
			std::fclose(*file);
			*file = nullptr;
		}
	}
	files.last.clear();
}

std::shared_ptr<Buffer> TakeBuffer(RenderContext& context, uint64_t size) {
	auto& files = *GetFiles();
	{
		std::scoped_lock lock(files.mutex);
		const auto found = std::ranges::find_if(files.pool, [&](const auto& buffer) {
			return buffer->Size() >= size && buffer->Size() / 4u <= size;
		});
		if (found != files.pool.end()) {
			auto buffer = std::move(*found);
			files.pool_bytes -= buffer->Size();
			files.pool.erase(found);
			return buffer;
		}
	}
	uint64_t capacity = uint64_t {64} << 10u;
	while (capacity < size) capacity <<= 1u;
	return std::make_shared<Buffer>(context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::Download, 0,
	                                AllFlags, capacity);
}

void GiveBuffer(Files& files, std::shared_ptr<Buffer>&& buffer) {
	if (files.pool_bytes + buffer->Size() <= PoolAtMost) {
		files.pool_bytes += buffer->Size();
		files.pool.push_back(std::move(buffer));
	}
}

[[nodiscard]] bool Reserve(uint64_t size) {
	if (g_in_flight.load(std::memory_order_relaxed) + size > InFlightAtMost) {
		g_dropped.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	g_in_flight.fetch_add(size, std::memory_order_relaxed);
	return true;
}

template <typename Write>
void WhenDone(RenderContext& context, std::shared_ptr<Buffer> buffer, uint64_t size, Write write) {
	context.GetCommandScheduler().DeferHostOperation(
	    [files = GetFiles(), buffer = std::move(buffer), size, write = std::move(write)]() mutable {
		    buffer->Invalidate(0, buffer->Size());
		    std::scoped_lock lock(files->mutex);
		    write(*files, std::span<const uint8_t>(buffer->Mapped().data(), size));
		    if (files->data != nullptr) std::fflush(files->data);
		    GiveBuffer(*files, std::move(buffer));
		    g_in_flight.fetch_sub(size, std::memory_order_relaxed);
	    });
}

std::vector<std::string> Words(const std::string& line) {
	std::istringstream       stream(line);
	std::vector<std::string> words;
	for (std::string word; stream >> word;) words.push_back(word);
	return words;
}

uint64_t Number(const std::vector<std::string>& words, size_t index, uint64_t fallback, int base = 10) {
	return index < words.size() ? std::strtoull(words[index].c_str(), nullptr, base) : fallback;
}

void ReadRules(State& s, const std::string& contents) {
	s.rules.clear();
	s.dumping        = nullptr;
	s.picture_step   = 0;
	s.stage_step     = 0;
	bool     ordered = false;
	bool     finish  = false;
	bool     shared  = false;
	bool     planes  = false;
	bool     waits   = false;
	bool     serial   = false;
	bool     parallel = false;
	bool     nocounters = false;
	bool     nodlss = false;
	bool     bothdlss = false;
	uint32_t split   = 0;
	std::string   text;
	std::istringstream lines(contents);
	for (std::string line; std::getline(lines, line);) {
		while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
		const auto words = Words(line);
		if (words.empty()) continue;
		text += (text.empty() ? "" : " | ") + line;
		Rule rule;
		if (words[0] == "order") {
			ordered = true;
		} else if (words[0] == "finish") {
			finish = true;
		} else if (words[0] == "shared") {
			shared = true;
		} else if (words[0] == "planes") {
			planes = true;
		} else if (words[0] == "watch" && words.size() == 3) {
			const auto begin = std::strtoull(words[1].c_str(), nullptr, 16);
			g_watch_begin.store(begin, std::memory_order_relaxed);
			g_watch_end.store(begin + std::strtoull(words[2].c_str(), nullptr, 16), std::memory_order_relaxed);
		} else if (words[0] == "images") {
			g_image_list.store(true, std::memory_order_relaxed);
		} else if (words[0] == "textures") {
			g_texture_list.store(true, std::memory_order_relaxed);
		} else if (words[0] == "gc" && words.size() == 3) {
			g_gc_pressure.store(Number(words, 1, 0) << 20u, std::memory_order_relaxed);
			g_gc_critical.store(Number(words, 2, 0) << 20u, std::memory_order_relaxed);
		} else if (words[0] == "pairs" && words.size() == 2) {
			rule.kind = RuleKind::Pairs;
			rule.hash = Number(words, 1, 0, 16);
			s.rules.push_back(rule);
		} else if (words[0] == "waits") {
			waits = true;
		} else if (words[0] == "serial") {
			serial = true;
		} else if (words[0] == "nodlss") {
			nodlss = true;
		} else if (words[0] == "bothdlss") {
			bothdlss = true;
		} else if (words[0] == "nocounters") {
			nocounters = true;
		} else if (words[0] == "parallel") {
			parallel = true;
		} else if (words[0] == "mem" && words.size() == 3) {
			std::scoped_lock lock(g_memory_mutex);
			g_memory_ranges.emplace_back(Number(words, 1, 0, 16), Number(words, 2, 0, 16));
			g_memory.store(true, std::memory_order_relaxed);
		} else if (words[0] == "residency") {
			g_residency.store(true, std::memory_order_relaxed);
		} else if (words[0] == "reload") {
			g_reload.store(true, std::memory_order_relaxed);
		} else if (words[0] == "split") {
			split = static_cast<uint32_t>(Number(words, 1, 1));
		} else if (words[0] == "users" && words.size() >= 5) {
			s.users        = {Number(words, 1, 0, 16), Number(words, 2, 0, 16), Number(words, 3, 0, 16)};
			s.users_frames = Number(words, 4, 4);
			s.users_rule       = {};
			s.users_rule.bytes = Number(words, 5, 16) << 10u;
			s.trace_from       = Number(words, 6, 0);
			s.trace_bytes      = Number(words, 7, 0);
		} else if (words[0] == "draws" && words.size() >= 4) {
			s.draws_marker     = words[1];
			s.draws_frames     = Number(words, 2, 4);
			s.draws_rule       = {};
			s.draws_rule.bytes = Number(words, 3, 16) << 10u;
		} else if (words[0] == "around") {
			s.stage_draw   = Number(words, 1, 0, 16);
			s.stage_step   = static_cast<uint32_t>(std::max<uint64_t>(Number(words, 2, 8), 1));
			s.stage_frames = Number(words, 3, 40);
			s.stage_light  = true;
		} else if (words[0] == "stages") {
			s.stage_light  = false;
			s.stage_step   = static_cast<uint32_t>(std::max<uint64_t>(Number(words, 1, 8), 1));
			s.stage_frames = Number(words, 2, 40);
			s.stage_draw   = Number(words, 3, 0, 16);
		} else if (words[0] == "picture") {
			s.picture_step = static_cast<uint32_t>(std::max<uint64_t>(Number(words, 1, 4), 1));
		} else if (words[0] == "skip" && words.size() >= 3) {
			if (words[1] == "marker") {
				rule.kind       = RuleKind::SkipMarker;
				const auto name = line.substr(line.find("marker") + 7);
				rule.marker     = GpuTime::InternMarker(name.c_str(), name.size() + 1);
			} else if (words[1] == "target") {
				rule.kind = RuleKind::SkipTarget;
				if (std::sscanf(words[2].c_str(), "%ux%u", &rule.width, &rule.height) != 2) continue;
			} else {
				rule.kind = words[1] == "vs" ? RuleKind::SkipVertex : words[1] == "ps" ? RuleKind::SkipPixel : RuleKind::SkipCompute;
				rule.hash = Number(words, 2, 0, 16);
				rule.nth  = static_cast<uint32_t>(Number(words, 3, 0));
			}
			s.rules.push_back(rule);
		} else if (words[0] == "dump" && words.size() >= 3) {
			rule.kind        = words[1] == "ps" ? RuleKind::DumpPixel : RuleKind::DumpCompute;
			if (words[1] == "step") {
				rule.dump_marker = words[2];
				std::ranges::replace(rule.dump_marker, '_', ' ');
			}
			rule.hash        = words[1] == "step" ? 0 : Number(words, 2, 0, 16);
			rule.bytes       = Number(words, 3, 256) << 10u;
			rule.image_bytes = Number(words, 4, 0) << 10u;
			rule.frames      = static_cast<uint32_t>(Number(words, 5, UINT32_MAX));
			rule.rows        = static_cast<uint32_t>(Number(words, 6, 0));
			s.rules.push_back(rule);
		}
	}
	g_ordered.store(ordered, std::memory_order_relaxed);
	g_finish.store(finish, std::memory_order_relaxed);
	LodStatsReport::CountersOff.store(nocounters, std::memory_order_relaxed);
	g_nodlss.store(nodlss, std::memory_order_relaxed);
	g_bothdlss.store(bothdlss, std::memory_order_relaxed);
	g_shared_stencil.store(shared, std::memory_order_relaxed);
	g_plane_log.store(planes, std::memory_order_relaxed);
	g_waits.store(waits, std::memory_order_relaxed);
	g_serial.store(serial, std::memory_order_relaxed);
	g_parallel.store(parallel, std::memory_order_relaxed);
	g_split.store(split, std::memory_order_relaxed);
	Log(fmt::format("R {} {} {}\n", g_flip.load(std::memory_order_relaxed) + 1, NowUs(), text));
}

struct WaitRow {
	uint64_t                     count   = 0;
	uint64_t                     ns      = 0;
	uint64_t                     max_ns  = 0;
	uint64_t                     changed = 0;
	uint32_t                     marker  = 0;
	uint32_t                     writer_marker = 0;
	std::map<uint64_t, uint32_t> values;
};

struct Written {
	uint64_t begin  = 0;
	uint64_t end    = 0;
	uint64_t code   = 0;
	uint32_t marker = 0;
	char     kind   = '-';
};

struct Waits {
	std::mutex                                                          mutex;
	std::vector<Written>                                                writes = std::vector<Written>(size_t {1} << 16u);
	uint64_t                                                            written = 0;
	std::unordered_map<uint64_t, uint64_t>                              hashes;
	std::unordered_map<uint64_t, uint32_t>                              last;
	std::map<std::tuple<std::string, std::string, uint64_t, uint64_t>, WaitRow> rows;
	int64_t                                                             since  = 0;
	uint64_t                                                            frames = 0;
};

Waits& GetWaits() {
	static auto* waits = new Waits;
	return *waits;
}

thread_local const char* t_site    = "-";
thread_local char        t_kind    = '-';
thread_local uint64_t    t_code    = 0;
thread_local uint32_t    t_waiting = 0;

int64_t WaitClock() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void PrintWaits() {
	auto&            w = GetWaits();
	std::scoped_lock lock(w.mutex);
	const auto       now = WaitClock();
	w.frames++;
	if (w.since == 0) w.since = now;
	if (now - w.since < 10'000'000'000) return;
	const auto frames = static_cast<double>(w.frames);
	const auto name   = [&](uint64_t code) {
		const auto found = w.hashes.find(code);
		return found != w.hashes.end() ? fmt::format("{:016x}", found->second) : fmt::format("@{:x}", code);
	};
	std::vector<std::pair<const std::tuple<std::string, std::string, uint64_t, uint64_t>*, const WaitRow*>> order;
	uint64_t execute = 0;
	uint64_t reader  = 0;
	for (const auto& [key, row]: w.rows) {
		order.emplace_back(&key, &row);
		(std::get<1>(key).starts_with("cp") ? reader : execute) += row.ns;
	}
	std::ranges::sort(order, [](const auto& a, const auto& b) { return a.second->ns > b.second->ns; });
	std::string text = fmt::format("W {} {} {} frames in {:.1f} s: waits of the execution thread {:.2f} ms per frame, of the command processor {:.2f}\n",
	                               g_flip.load(std::memory_order_relaxed), NowUs(), w.frames, static_cast<double>(now - w.since) / 1e9,
	                               static_cast<double>(execute) / 1e6 / frames, static_cast<double>(reader) / 1e6 / frames);
	for (size_t i = 0; i < std::min<size_t>(order.size(), 40); i++) {
		const auto& [site, how, read_by, written_by] = *order[i].first;
		const auto& row = *order[i].second;
		text += fmt::format("W   {:6.2f} ms/f {:6.2f}/f max {:5.1f} ms | {} {} | by {} m{} | written by {} m{} | changed {} of {}, {} addresses:",
		                    static_cast<double>(row.ns) / 1e6 / frames, static_cast<double>(row.count) / frames,
		                    static_cast<double>(row.max_ns) / 1e6, site, how, name(read_by), row.marker, name(written_by),
		                    row.writer_marker, row.changed, row.count, row.values.size());
		size_t shown = 0;
		for (const auto& [address, value]: row.values) {
			if (++shown > 4) break;
			text += fmt::format(" {:x}={:x}", address, value);
		}
		text += "\n";
	}
	Log(text);
	w.rows.clear();
	w.since  = now;
	w.frames = 0;
}

struct SerialRow {
	uint64_t count  = 0;
	uint64_t groups = 0;
	uint32_t most   = 0;
};

struct Serial {
	std::map<std::tuple<uint64_t, uint32_t, bool>, SerialRow> rows;
	int64_t                                                   since  = 0;
	uint64_t                                                  frames = 0;
};

Serial& GetSerial() {
	static auto* serial = new Serial;
	return *serial;
}

void PrintSerial() {
	auto&      s   = GetSerial();
	const auto now = WaitClock();
	s.frames++;
	if (s.since == 0) s.since = now;
	if (now - s.since < 10'000'000'000) return;
	const auto  frames = static_cast<double>(s.frames);
	uint64_t    count  = 0;
	uint64_t    groups = 0;
	std::string text;
	for (const auto& [key, row]: s.rows) {
		const auto& [hash, mode, serial] = key;
		if (serial) {
			count += row.count;
			groups += row.groups;
		}
		text += fmt::format("S   cs {:016x} mode {:#x} {}: {:.2f} dispatches per frame, {:.1f} groups per frame, at most {}\n", hash, mode,
		                    serial ? "group by group" : "as one", static_cast<double>(row.count) / frames,
		                    static_cast<double>(row.groups) / frames, row.most);
	}
	Log(fmt::format("S {} {} {} frames in {:.1f} s: ordered append, group by group {:.2f} dispatches with {:.1f} groups per frame{}\n{}",
	                g_flip.load(std::memory_order_relaxed), NowUs(), s.frames, static_cast<double>(now - s.since) / 1e9,
	                static_cast<double>(count) / frames, static_cast<double>(groups) / frames,
	                g_parallel.load(std::memory_order_relaxed) ? " (run as one now)" : "", text));
	s.rows.clear();
	s.since  = now;
	s.frames = 0;
}

void ClearRules(State& s) {
	s.rules.clear();
	s.dumping      = nullptr;
	s.picture_step = 0;
	s.stage_step   = 0;
	g_ordered.store(false, std::memory_order_relaxed);
	g_finish.store(false, std::memory_order_relaxed);
	g_shared_stencil.store(false, std::memory_order_relaxed);
	g_plane_log.store(false, std::memory_order_relaxed);
	g_waits.store(false, std::memory_order_relaxed);
	g_serial.store(false, std::memory_order_relaxed);
	g_parallel.store(false, std::memory_order_relaxed);
	g_watch_end.store(0, std::memory_order_relaxed);
	g_split.store(0, std::memory_order_relaxed);
	g_nodlss.store(false, std::memory_order_relaxed);
	g_bothdlss.store(false, std::memory_order_relaxed);
}

template <typename Values>
std::string Hex(const Values& values, size_t count) {
	std::string text;
	for (size_t i = 0; i < count; i++) text += fmt::format(" {:08x}", values[i]);
	return text;
}

std::string Describe(RenderContext& context, const PreparedBindings& bindings) {
	const auto& program   = bindings.runtime->module->info;
	const auto& resources = *bindings.runtime->resources;
	std::string text = fmt::format("user{}\nsrt{}\ntables {}\n", Hex(resources.user_data, resources.user_data.size()),
	                               Hex(resources.flattened_srt, resources.flattened_srt.size()),
	                               bindings.table_images.size());
	for (size_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& buffer = program.info.buffers[i];
		const auto  index  = buffer.descriptor_index;
		const auto  known  = index < bindings.buffer_sources.size();
		text += fmt::format("buffer {} descriptor {} uniform {} read {} written {} formatted {} format {} address {:x} size {}:", i,
		                    index, buffer.uniform_index, buffer.read, buffer.written, buffer.formatted,
		                    static_cast<uint32_t>(buffer.descriptor_format),
		                    known ? bindings.buffer_sources[index].address : 0, known ? bindings.buffer_sources[index].size : 0);
		if (i < resources.buffers.size()) text += Hex(resources.buffers[i].dwords, resources.buffers[i].dword_count);
		text += "\n";
	}
	for (size_t i = 0; i < program.info.images.size(); i++) {
		text += fmt::format("image {} written {}", i, program.info.images[i].written);
		if (i < bindings.images.size() && bindings.images[i].image_id) {
			const auto& image = context.GetTextureCache().GetImage(bindings.images[i].image_id);
			const auto& view  = bindings.images[i].desc.view_info;
			text += fmt::format(" address {:x} guest_format {} format {} {}x{}x{} levels {} layers {} tile {} view {} level {}+{} "
			                    "min_lod {} layer {}+{} linear {}",
			                    image.info.data.address, static_cast<uint32_t>(image.info.guest_format),
			                    static_cast<uint32_t>(image.info.pixel_format), image.info.extent.width,
			                    image.info.extent.height, image.info.extent.depth, image.info.resources.levels,
			                    image.info.resources.layers, static_cast<uint32_t>(image.info.tile_mode),
			                    static_cast<uint32_t>(view.format), view.base_level, view.level_count, view.min_lod,
			                    view.base_layer, view.layer_count, image.info.LinearSize());
		}
		text += ":";
		if (i < resources.images.size()) text += Hex(resources.images[i].dwords, resources.images[i].dword_count);
		text += "\n";
	}
	for (size_t i = 0; i < resources.samplers.size(); i++) {
		text += fmt::format("sampler {}:{}\n", i, Hex(resources.samplers[i].dwords, resources.samplers[i].dword_count));
	}
	return text;
}

struct Source {
	vk::Buffer buffer = nullptr;
	uint64_t   offset = 0;
	uint64_t   size   = 0;
};

Source FindSource(const PreparedBindings& bindings, uint32_t descriptor, uint32_t uniform) {
	if (descriptor < bindings.buffers.size() && descriptor < bindings.buffer_sources.size()) {
		const auto& view   = bindings.buffers[descriptor];
		const auto& source = bindings.buffer_sources[descriptor];
		if (source.address != 0 && view.buffer != nullptr && view.range != VK_WHOLE_SIZE && view.range >= source.size &&
		    source.size != 0) {
			return {view.buffer, view.offset + (view.range - source.size), source.size};
		}
	}
	if (uniform < bindings.uniform_buffers.size()) {
		const auto& view = bindings.uniform_buffers[uniform];
		if (view.buffer != nullptr && view.range != VK_WHOLE_SIZE && view.range != 0) {
			return {view.buffer, view.offset, view.range};
		}
	}
	return {};
}

struct Copy {
	Part       part;
	Source     source;
	uint32_t   image = UINT32_MAX;
	std::vector<vk::BufferImageCopy> regions;
};

void Save(RenderContext& context, std::vector<Copy>& copies, uint64_t size) {
	if (copies.empty() || !Reserve(size)) {
		return;
	}
	auto  buffer    = TakeBuffer(context, size);
	auto& scheduler = context.GetCommandScheduler();
	scheduler.EndRendering();
	CheckBarrier(scheduler.Current().Handle());
	std::vector<Part> parts;
	parts.reserve(copies.size());
	for (auto& copy: copies) {
		if (copy.image == UINT32_MAX) {
			const vk::BufferCopy region {copy.source.offset, copy.part.at, copy.part.header.bytes};
			scheduler.Current().Handle().copyBuffer(copy.source.buffer, buffer->Handle(), 1, &region);
		} else {
			auto& image = context.GetTextureCache().GetImage(ImageId {copy.image});
			image.Download(copy.regions, buffer->Handle(), copy.part.at, copy.part.header.bytes);
		}
		parts.push_back(copy.part);
	}
	CheckBarrier(scheduler.Current().Handle());
	WhenDone(context, std::move(buffer), size, [parts = std::move(parts)](Files& files, std::span<const uint8_t> bytes) {
		for (const auto& part: parts) WriteData(files, part.header, bytes.subspan(part.at, part.header.bytes));
	});
}

void AddBuffers(const PreparedBindings& bindings, const Rule& rule, uint32_t nth, bool after, std::vector<Copy>& copies,
                uint64_t& size) {
	const auto& program = bindings.runtime->module->info;
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& resource = program.info.buffers[i];
		if (after && !resource.written) {
			continue;
		}
		const auto source = FindSource(bindings, resource.descriptor_index, resource.uniform_index);
		if (source.buffer == nullptr) {
			continue;
		}
		Copy copy;
		copy.source              = source;
		copy.part.at             = size;
		copy.part.header.kind    = after ? DataKind::BufferAfter : DataKind::BufferBefore;
		copy.part.header.flip    = g_flip.load(std::memory_order_relaxed) + 1;
		copy.part.header.hash    = rule.hash;
		copy.part.header.nth     = nth;
		copy.part.header.index   = i;
		copy.part.header.address = resource.descriptor_index < bindings.buffer_sources.size()
		                               ? bindings.buffer_sources[resource.descriptor_index].address
		                               : 0;
		copy.part.header.full_size = source.size;
		copy.part.header.bytes     = std::min(source.size, rule.bytes);
		copy.part.header.flags     = copy.part.header.bytes < source.size ? Truncated : 0u;
		size += (copy.part.header.bytes + PartAlign - 1) / PartAlign * PartAlign;
		copies.push_back(std::move(copy));
	}
}

void AddImages(RenderContext& context, const PreparedBindings& bindings, const Rule& rule, uint32_t nth, bool after,
               std::vector<Copy>& copies, uint64_t& size) {
	const auto& program = bindings.runtime->module->info;
	for (uint32_t i = 0; i < bindings.images.size(); i++) {
		const auto& binding = bindings.images[i];
		if (!binding.image_id || (after && (i >= program.info.images.size() || !program.info.images[i].written))) {
			continue;
		}
		const auto& image = context.GetTextureCache().GetImage(binding.image_id);
		const auto& info  = image.info;
		if (info.samples != 1) {
			continue;
		}
		const bool depth = info.IsDepth();
		const auto view  = std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
		const bool plane = depth && view != image.views.end() && view->info.aspect == vk::ImageAspectFlagBits::eStencil;
		const auto aspect = plane   ? vk::ImageAspectFlagBits::eStencil
		                    : depth ? vk::ImageAspectFlagBits::eDepth
		                            : vk::ImageAspectFlagBits::eColor;
		const bool crop  = rule.rows != 0 && rule.rows < info.extent.height && !info.IsBlock() && info.extent.depth == 1;
		const auto texel = plane ? 1u : depth ? DepthAspectTransferBytes(info.pixel_format) : info.bytes_per_block;
		const auto bytes = crop    ? uint64_t {info.extent.width} * rule.rows * texel
		                   : depth ? uint64_t {info.extent.width} * info.extent.height * info.resources.layers * texel
		                           : info.LinearSize();
		if (bytes == 0 || bytes > rule.image_bytes) {
			continue;
		}
		Copy copy;
		copy.image   = binding.image_id.index;
		copy.part.at = size;
		if (crop) {
			copy.regions = {vk::BufferImageCopy {
			    size, 0, 0, {aspect, 0, 0, 1}, {}, {info.extent.width, rule.rows, 1}}};
		} else if (depth) {
			copy.regions = {vk::BufferImageCopy {
			    size, 0, 0, {aspect, 0, 0, info.resources.layers}, {}, {info.extent.width, info.extent.height, 1}}};
		} else {
			copy.regions = info.BufferCopies(size);
		}
		auto& header     = copy.part.header;
		header.kind      = after ? DataKind::ImageAfter : DataKind::Image;
		header.flags     = crop ? Truncated : 0u;
		header.flip      = g_flip.load(std::memory_order_relaxed) + 1;
		header.hash      = rule.hash;
		header.nth       = nth;
		header.index     = i;
		header.address   = plane ? info.stencil.address : info.data.address;
		header.full_size = bytes;
		header.format    = static_cast<uint32_t>(plane ? vk::Format::eS8Uint : info.pixel_format);
		header.width     = info.extent.width;
		header.height    = crop ? rule.rows : info.extent.height;
		header.extra0    = static_cast<uint32_t>(info.guest_format) | info.resources.levels << 16u;
		header.extra1    = info.resources.layers | (copy.regions.empty() ? 0u : copy.regions[0].bufferRowLength) << 16u;
		header.bytes     = bytes;
		size += (bytes + PartAlign - 1) / PartAlign * PartAlign;
		copies.push_back(std::move(copy));
	}
}

}

bool Active() {
	return g_active.load(std::memory_order_relaxed);
}

bool Ordered() {
	return g_ordered.load(std::memory_order_relaxed);
}

bool FinishAtFlip() {
	return g_finish.load(std::memory_order_relaxed);
}

bool SharedStencil() {
	return g_shared_stencil.load(std::memory_order_relaxed);
}

bool GameUpscalerKept() {
	return g_nodlss.load(std::memory_order_relaxed);
}

bool GameUpscalerBoth() {
	return g_bothdlss.load(std::memory_order_relaxed);
}

bool PlaneLog() {
	return g_plane_log.load(std::memory_order_relaxed);
}

bool Watches(uint64_t address, uint64_t size) {
	return address < g_watch_end.load(std::memory_order_relaxed) &&
	       address + size > g_watch_begin.load(std::memory_order_relaxed);
}

void NoteWatched(const char* what, uint64_t address, uint64_t size, uint64_t other) {
	Note(fmt::format("watch {} {:x} size {:x} other {:x}", what, address, size, other));
}

bool TakeImageList() {
	return g_image_list.load(std::memory_order_relaxed) && g_image_list.exchange(false, std::memory_order_relaxed);
}

bool TakeTextureList() {
	return g_texture_list.load(std::memory_order_relaxed) && g_texture_list.exchange(false, std::memory_order_relaxed);
}

bool CollectLimits(uint64_t& pressure, uint64_t& critical) {
	const auto value = g_gc_critical.load(std::memory_order_relaxed);
	if (value == 0) {
		return false;
	}
	pressure = g_gc_pressure.load(std::memory_order_relaxed);
	critical = value;
	return true;
}

void NoteReader(char kind, uint64_t code) {
	t_kind = kind;
	t_code = code;
}

void NoteReaderHash(uint64_t hash) {
	if (!g_waits.load(std::memory_order_relaxed)) return;
	auto&            w = GetWaits();
	std::scoped_lock lock(w.mutex);
	w.hashes[t_code] = hash;
}

void NoteWritten(uint64_t address, uint64_t size) {
	if (!g_waits.load(std::memory_order_relaxed)) return;
	auto&            w = GetWaits();
	std::scoped_lock lock(w.mutex);
	w.writes[w.written++ % w.writes.size()] = {address, address + size, t_code, GpuTime::CurrentMarker(), t_kind};
}

const char* EnterSite(const char* site) {
	return std::exchange(t_site, site);
}

WaitScope::WaitScope(const char* how, uint64_t address, uint64_t size): m_how(how), m_address(address), m_size(size) {
	if (t_waiting++ == 0 && g_waits.load(std::memory_order_relaxed)) m_start = WaitClock();
}

WaitScope::~WaitScope() {
	t_waiting--;
	if (m_start == 0) return;
	const auto ns = static_cast<uint64_t>(WaitClock() - m_start);
	if (ns < 20'000) return;
	uint32_t   value   = 0;
	const auto address = m_address & ~uint64_t {3};
	const bool known   = m_size != 0 && Libs::LibKernel::Memory::TryReadBacking(address, &value, sizeof(value));
	auto&            w = GetWaits();
	std::scoped_lock lock(w.mutex);
	Written writer;
	if (m_size != 0) {
		for (uint64_t i = 0; i < std::min<uint64_t>(w.written, w.writes.size()); i++) {
			const auto& write = w.writes[(w.written - 1 - i) % w.writes.size()];
			if (write.begin < m_address + m_size && m_address < write.end) {
				writer = write;
				break;
			}
		}
	}
	auto& row = w.rows[{std::string(t_site) + " " + t_kind, m_how, t_code, writer.code}];
	row.count++;
	row.ns += ns;
	row.max_ns        = std::max(row.max_ns, ns);
	row.marker        = GpuTime::CurrentMarker();
	row.writer_marker = writer.marker;
	if (known) {
		const auto found = w.last.find(address);
		row.changed += found == w.last.end() || found->second != value ? 1u : 0u;
		w.last[address] = value;
		if (row.values.size() < 64 || row.values.contains(address)) row.values[address] = value;
	}
}

void MemoryStep(const GraphicContext& graphics, const char* where, uint64_t number) {
	static std::mutex mutex;
	static uint64_t   last  = 0;
	static uint32_t   calls = 0;
	static const auto start = std::chrono::steady_clock::now();
	vk::PhysicalDeviceMemoryBudgetPropertiesEXT budget {};
	vk::PhysicalDeviceMemoryProperties2         properties {};
	properties.pNext = &budget;
	{
		std::lock_guard lock(mutex);
		if (++calls > 40000u) return;
	}
	graphics.physical_device.getMemoryProperties2(&properties);
	uint64_t used = 0, limit = 0;
	for (uint32_t heap = 0; heap < properties.memoryProperties.memoryHeapCount; heap++) {
		if (properties.memoryProperties.memoryHeaps[heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
			used += budget.heapUsage[heap];
			limit += budget.heapBudget[heap];
		}
	}
	std::lock_guard lock(mutex);
	if ((used > last ? used - last : last - used) < (uint64_t {8} << 20u)) return;
	if (std::FILE* file = std::fopen("memory_steps.txt", last == 0 ? "w" : "a"); file != nullptr) {
		fmt::print(file, "{:7.2f} s  {:>5} -> {:>5} MiB ({:+}) of {}  {} {}\n",
		           std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), last >> 20u, used >> 20u,
		           (static_cast<int64_t>(used) - static_cast<int64_t>(last)) >> 20, limit >> 20u, where, number);
		std::fclose(file);
	}
	last = used;
}

void DumpMemory(RenderContext& context) {
	if (!g_memory.load(std::memory_order_relaxed) || !g_memory.exchange(false, std::memory_order_relaxed)) return;
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	{
		std::scoped_lock lock(g_memory_mutex);
		ranges.swap(g_memory_ranges);
	}
	auto&             cache = context.GetBufferCache();
	std::vector<Copy> copies;
	uint64_t          size  = 0;
	uint32_t          index = 0;
	for (const auto& [address, bytes]: ranges) {
		DataHeader header;
		header.flip      = g_flip.load(std::memory_order_relaxed) + 1;
		header.index     = index++;
		header.address   = address;
		header.full_size = bytes;
		std::vector<uint8_t> guest(bytes);
		if (!context.IsMapped(address, bytes)) {
			Log("M " + std::to_string(address) + " is not mapped");
			continue;
		}
		if (Libs::LibKernel::Memory::TryReadBacking(address, guest.data(), bytes)) {
			auto&            files = *GetFiles();
			std::scoped_lock lock(files.mutex);
			header.kind = DataKind::BufferAfter;
			WriteData(files, header, guest);
		}
		Log("M " + std::to_string(address) + " registered " + std::to_string(cache.IsRegionRegistered(address, bytes)) +
		    " cpu modified " + std::to_string(cache.IsRegionCpuModified(address, bytes)) + " gpu modified " +
		    std::to_string(cache.IsRegionGpuModified(address, bytes)));
		if (!cache.IsRegionRegistered(address, bytes)) continue;
		// The buffer as it is: ObtainBuffer would upload what is missing.
		auto& buffer = cache.GetBuffer(cache.FindBuffer(address, bytes));
		Copy  copy;
		copy.source            = {buffer.Handle(), buffer.Offset(address), bytes};
		copy.part.at           = size;
		copy.part.header       = header;
		copy.part.header.kind  = DataKind::BufferBefore;
		copy.part.header.bytes = bytes;
		size += (bytes + PartAlign - 1) / PartAlign * PartAlign;
		copies.push_back(std::move(copy));
	}
	Save(context, copies, size);
}

bool TakeResidency() {
	return g_residency.load(std::memory_order_relaxed) && g_residency.exchange(false, std::memory_order_relaxed);
}

void Residency(RenderContext& context) {
	struct Block {
		VkDeviceMemory memory      = nullptr;
		uint64_t       size        = 0;
		uint64_t       used        = 0;
		uint64_t       at          = 0;
		uint64_t       best        = 0;
		uint32_t       type        = 0;
		bool           dedicated   = false;
		vk::Buffer     probe       = nullptr;
		uint64_t       probe_bytes = 0;
		double         rate        = -1.0;
		std::map<std::string, std::pair<uint32_t, uint64_t>> kinds;
	};
	struct Job {
		vk::QueryPool             pool    = nullptr;
		vk::Buffer                scratch = nullptr;
		std::vector<vk::Buffer>   sources;
		std::vector<uint64_t>     bytes;
	};
	constexpr uint64_t ProbeBytes = uint64_t {4} << 20u;
	std::vector<MemoryUser> users;
	context.GetBufferCache().ListMemory(users);
	context.GetTextureCache().ListMemory(users);
	if (auto* rt = context.GetRayTracing(); rt != nullptr) rt->ListMemory(users);
	auto& graphics  = context.GetGraphics();
	auto  allocator = graphics.allocator;
	auto  device    = graphics.device;
	std::map<VkDeviceMemory, Block> blocks;
	std::vector<VkDeviceMemory>     owner(users.size());
	for (size_t i = 0; i < users.size(); i++) {
		VmaAllocationInfo2 info {};
		vmaGetAllocationInfo2(allocator, users[i].allocation, &info);
		auto& block     = blocks[info.allocationInfo.deviceMemory];
		owner[i]        = info.allocationInfo.deviceMemory;
		block.memory    = info.allocationInfo.deviceMemory;
		block.size      = info.blockSize;
		block.type      = info.allocationInfo.memoryType;
		block.dedicated = info.dedicatedMemory != 0;
		block.used += info.allocationInfo.size;
		auto& kind = block.kinds[users[i].kind];
		kind.first++;
		kind.second += info.allocationInfo.size;
		if (info.allocationInfo.size > block.best) {
			block.best = info.allocationInfo.size;
			block.at   = info.allocationInfo.offset;
		}
	}
	const auto& properties = graphics.physical_device_memory_properties;
	const auto  local      = [&](uint32_t type) { return bool(properties.memoryTypes[type].propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal); };
	auto        scratch    = std::make_unique<Buffer>(graphics, context.GetCommandScheduler(), MemoryUsage::DeviceLocal, 0, AllFlags, ProbeBytes);
	auto        job        = std::make_unique<Job>();
	std::vector<Block*> probed;
	for (auto& [memory, block]: blocks) {
		if (block.best < (uint64_t {128} << 10u)) continue;
		vk::BufferCreateInfo create {};
		create.size  = std::min<uint64_t>(block.best / 2u, ProbeBytes) & ~uint64_t {0xffff};
		create.usage = vk::BufferUsageFlagBits::eTransferSrc;
		if (device.createBuffer(&create, nullptr, &block.probe) != vk::Result::eSuccess) continue;
		const auto need = device.getBufferMemoryRequirements(block.probe);
		const auto at   = (block.at + need.alignment - 1u) / need.alignment * need.alignment;
		if ((need.memoryTypeBits >> block.type & 1u) == 0 || at + need.size > block.size ||
		    device.bindBufferMemory(block.probe, vk::DeviceMemory(memory), at) != vk::Result::eSuccess) {
			device.destroyBuffer(block.probe, nullptr);
			block.probe = nullptr;
			continue;
		}
		block.probe_bytes = create.size;
		job->sources.push_back(block.probe);
		job->bytes.push_back(create.size);
		probed.push_back(&block);
	}
	vk::QueryPoolCreateInfo query {};
	query.queryType  = vk::QueryType::eTimestamp;
	query.queryCount = static_cast<uint32_t>(probed.size() * 2u + 2u);
	EXIT_NOT_IMPLEMENTED(device.createQueryPool(&query, nullptr, &job->pool) != vk::Result::eSuccess);
	job->scratch    = scratch->Handle();
	auto& scheduler = context.GetCommandScheduler();
	auto& command   = scheduler.Current();
	command.EndRendering();
	const Job* raw = job.get();
	command.Handle().Custom([raw](vk::CommandBuffer c) {
		const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
		                                 .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite};
		const auto full = [&] {
			c.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eAllCommands, {}, 1, &barrier, 0,
			                  nullptr, 0, nullptr);
		};
		c.resetQueryPool(raw->pool, 0, static_cast<uint32_t>(raw->sources.size() * 2u));
		for (size_t i = 0; i < raw->sources.size(); i++) {
			const vk::BufferCopy region {.srcOffset = 0, .dstOffset = 0, .size = raw->bytes[i]};
			full();
			c.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, raw->pool, static_cast<uint32_t>(i * 2u));
			c.copyBuffer(raw->sources[i], raw->scratch, 1, &region);
			full();
			c.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, raw->pool, static_cast<uint32_t>(i * 2u + 1u));
		}
	});
	scheduler.Finish();
	std::vector<uint64_t> stamps(probed.size() * 2u);
	if (!stamps.empty() &&
	    device.getQueryPoolResults(job->pool, 0, static_cast<uint32_t>(stamps.size()), stamps.size() * 8u, stamps.data(), 8u,
	                               vk::QueryResultFlagBits::e64) == vk::Result::eSuccess) {
		for (size_t i = 0; i < probed.size(); i++) {
			const auto ns   = static_cast<double>(stamps[i * 2u + 1u] - stamps[i * 2u]) * graphics.physical_device_properties.limits.timestampPeriod;
			probed[i]->rate = static_cast<double>(probed[i]->probe_bytes) / std::max(ns, 1.0);
		}
	}
	device.destroyQueryPool(job->pool, nullptr);
	for (auto* block: probed) device.destroyBuffer(block->probe, nullptr);

	std::string        text;
	VmaTotalStatistics stats {};
	vmaCalculateStatistics(allocator, &stats);
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t heap = 0; heap < properties.memoryHeapCount; heap++) {
		const auto& s = stats.memoryHeap[heap].statistics;
		text += fmt::format("V heap {} of {} MiB{}: used by the process {} of a budget of {}; blocks {} with {} MiB, {} pieces with {} MiB\n", heap,
		                    properties.memoryHeaps[heap].size >> 20u,
		                    properties.memoryHeaps[heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal ? " on the card" : "",
		                    budgets[heap].usage >> 20u, budgets[heap].budget >> 20u, s.blockCount, s.blockBytes >> 20u, s.allocationCount,
		                    s.allocationBytes >> 20u);
	}
	for (uint32_t type = 0; type < properties.memoryTypeCount; type++) {
		const auto& s = stats.memoryType[type].statistics;
		if (s.blockBytes == 0) continue;
		text += fmt::format("V type {} heap {} {}: blocks {} with {} MiB, {} pieces with {} MiB\n", type, properties.memoryTypes[type].heapIndex,
		                    vk::to_string(properties.memoryTypes[type].propertyFlags), s.blockCount, s.blockBytes >> 20u, s.allocationCount,
		                    s.allocationBytes >> 20u);
	}
	const auto place = [&](const Block& block) {
		return !local(block.type) ? "system (chosen)" : block.rate < 0 ? "not timed" : block.rate < 40.0 ? "system (moved out)" : "card";
	};
	std::map<std::pair<std::string, std::string>, std::pair<uint32_t, uint64_t>> sums;
	std::map<std::string, std::pair<uint32_t, uint64_t>>                         totals;
	for (const auto& [memory, block]: blocks) {
		(void)memory;
		auto& total = totals[place(block)];
		total.first++;
		total.second += block.size;
		for (const auto& [kind, value]: block.kinds) {
			auto& sum = sums[{place(block), kind}];
			sum.first += value.first;
			sum.second += value.second;
		}
	}
	for (const auto& [name, total]: totals) text += fmt::format("V place {}: {} blocks with {} MiB\n", name, total.first, total.second >> 20u);
	for (const auto& [key, sum]: sums) text += fmt::format("V   {} {}: {} pieces with {:.1f} MiB\n", key.first, key.second, sum.first, static_cast<double>(sum.second) / 1048576.0);
	for (const auto& [memory, block]: blocks) {
		text += fmt::format("B {:x} type {} size {:.2f} MiB used {:.2f} {} {:.1f} GB/s {}:", reinterpret_cast<uint64_t>(memory), block.type,
		                    static_cast<double>(block.size) / 1048576.0, static_cast<double>(block.used) / 1048576.0,
		                    block.dedicated ? "own" : "shared", block.rate, place(block));
		for (const auto& [kind, value]: block.kinds) text += fmt::format(" {} {} {:.2f}", kind, value.first, static_cast<double>(value.second) / 1048576.0);
		text += "\n";
	}
	for (size_t i = 0; i < users.size(); i++) {
		const auto& block = blocks[owner[i]];
		if (users[i].kind == "buffer" || (local(block.type) && block.rate >= 0 && block.rate < 40.0)) {
			text += fmt::format("U {} {:x} size {:x} age {} {} {:.1f}\n", users[i].kind, users[i].address, users[i].size, users[i].age, place(block), block.rate);
		}
	}
	Log(text);
}

bool TakeReload() {
	return g_reload.load(std::memory_order_relaxed) && g_reload.exchange(false, std::memory_order_relaxed);
}

void Note(const std::string& text) {
	Log(fmt::format("P {} {} marker {} {}\n", g_flip.load(std::memory_order_relaxed) + 1, NowUs(),
	                GpuTime::CurrentMarker(), text));
}

void NoteTarget(const std::string& text) {
	static thread_local std::string last;
	if (text != last) {
		last = text;
		Note(text);
	}
}

void NoteFill(uint64_t address, uint32_t value, uint64_t hash) {
	if (PlaneLog()) {
		Note(fmt::format("fill {:x} value {} shader {:016x}", address, value, hash));
	}
}

uint32_t SplitCheckPeriod(uint32_t configured) {
	const auto split = g_split.load(std::memory_order_relaxed);
	return split != 0 ? split : configured;
}

bool ForcePairs(uint64_t hash) {
	if (!Active()) {
		return false;
	}
	auto& s = GetState();
	return std::ranges::any_of(s.rules, [&](const Rule& rule) { return rule.kind == RuleKind::Pairs && rule.hash == hash; });
}

bool Parallel(uint64_t hash, uint32_t groups, uint32_t mode, bool serial) {
	if (g_serial.load(std::memory_order_relaxed)) {
		auto& row = GetSerial().rows[{hash, mode, serial}];
		row.count++;
		row.groups += groups;
		row.most = std::max(row.most, groups);
	}
	return g_parallel.load(std::memory_order_relaxed);
}

bool SkipDispatch(uint64_t hash) {
	if (!Active()) {
		return false;
	}
	auto& s    = GetState();
	bool  skip = false;
	for (auto& rule: s.rules) {
		if (rule.kind == RuleKind::SkipCompute && rule.hash == hash) {
			rule.seen++;
			skip |= rule.nth == 0 || rule.seen == rule.nth;
		} else if (rule.kind == RuleKind::SkipMarker && rule.marker == GpuTime::CurrentMarker()) {
			skip = true;
		}
	}
	s.skipped_dispatches += skip ? 1u : 0u;
	return skip;
}

bool SkipDraw(uint64_t vertex_hash, uint64_t pixel_hash, uint32_t width, uint32_t height) {
	if (!Active()) {
		return false;
	}
	auto& s    = GetState();
	bool  skip = false;
	for (auto& rule: s.rules) {
		switch (rule.kind) {
			case RuleKind::SkipVertex:
			case RuleKind::SkipPixel:
				if (rule.hash == (rule.kind == RuleKind::SkipVertex ? vertex_hash : pixel_hash)) {
					rule.seen++;
					skip |= rule.nth == 0 || rule.seen == rule.nth;
				}
				break;
			case RuleKind::SkipMarker: skip |= rule.marker == GpuTime::CurrentMarker(); break;
			case RuleKind::SkipTarget: skip |= rule.width == width && rule.height == height; break;
			default: break;
		}
	}
	s.skipped_draws += skip ? 1u : 0u;
	return skip;
}

// The colliders of the cloth shader: parameters -> sets -> arrays -> trees. Kind 1: as the GPU sees them now, kind 2: as the CPU does.
void AddColliders(RenderContext& context, const PreparedBindings& bindings, const Rule& rule, uint32_t nth,
                  std::vector<Copy>& copies, uint64_t& size) {
	const auto& user = bindings.runtime->resources->user_data;
	if (user.size() < 2) return;
	auto&      cache = context.GetBufferCache();
	const auto read  = [&](uint64_t address, void* data, uint64_t bytes) {
		return address >> 32u != 0 && address >> 40u == 0 && context.IsMapped(address, bytes) &&
		       Libs::LibKernel::Memory::TryReadBacking(address, data, bytes);
	};
	uint32_t   index = 100;
	std::vector<uint64_t> done;
	const auto save = [&](uint64_t address, uint64_t bytes) {
		if (std::ranges::find(done, address) != done.end()) return;
		done.push_back(address);
		std::vector<uint8_t> guest(bytes);
		DataHeader           header;
		header.flip      = g_flip.load(std::memory_order_relaxed) + 1;
		header.hash      = rule.hash;
		header.nth       = nth;
		header.index     = index++;
		header.address   = address;
		header.full_size = bytes;
		if (!read(address, guest.data(), bytes)) return;
		const bool registered = cache.IsRegionRegistered(address, bytes);
		header.extra0 = (registered ? 1u : 0u) | (cache.IsRegionCpuModified(address, bytes) ? 2u : 0u) |
		                (cache.IsRegionGpuModified(address, bytes) ? 4u : 0u);
		{
			auto&            files = *GetFiles();
			std::scoped_lock lock(files.mutex);
			header.kind = DataKind::BufferAfter;
			WriteData(files, header, guest);
		}
		if (!registered) return;
		auto& source = cache.GetBuffer(cache.FindBuffer(address, bytes));
		Copy  copy;
		copy.source            = {source.Handle(), source.Offset(address), bytes};
		copy.part.at           = size;
		copy.part.header       = header;
		copy.part.header.kind  = DataKind::BufferBefore;
		copy.part.header.bytes = bytes;
		size += (bytes + PartAlign - 1) / PartAlign * PartAlign;
		copies.push_back(std::move(copy));
	};
	const auto base = user[0] | (uint64_t {user[1]} << 32u);
	save(base, 512);
	std::array<uint64_t, 4> sets {};
	if (!read(base + 24, sets.data(), sizeof(sets))) return;
	for (const auto set: sets) {
		std::array<uint32_t, 4> words {};
		if (!read(set + 136, words.data(), sizeof(words))) continue;
		save(set, 256);
		const auto array = words[0] | (uint64_t {words[1] & 0xffffu} << 32u);
		const auto count = std::min(words[2], 128u);
		if (count == 0) continue;
		save(array, uint64_t {count} * 168u);
		for (uint32_t i = 0; i < count; i++) {
			uint64_t tree = 0;
			if (read(array + i * 168u + 160u, &tree, sizeof(tree)) && tree != 0) {
				uint64_t bytes = 65536;
				while (bytes > 256 && !context.IsMapped(tree, bytes)) bytes /= 2;
				save(tree, bytes);
			}
		}
	}
}

void BeforeShader(RenderContext& context, CommandBuffer& buffer, uint64_t hash, bool pixel,
                  const PreparedBindings& bindings) {
	if (!Active() || !bindings.runtime || !*bindings.runtime ||
	    &buffer != &context.GetCommandScheduler().Current()) {
		return;
	}
	auto& s   = GetState();
	s.dumping = nullptr;
	if (s.users[2] != 0) {
		const auto flip = g_flip.load(std::memory_order_relaxed) + 1;
		if (flip != s.users_flip) {
			s.users_flip = flip;
			s.users_nth  = 0;
			if (s.users_frames == 0) s.users[2] = 0;
			else s.users_frames--;
		}
		s.users_nth++;
		const bool uses = s.users[2] != 0 && std::ranges::any_of(bindings.buffer_sources, [&](const auto& source) {
			return source.size != 0 && ((source.address < s.users[0] + s.users[2] && s.users[0] < source.address + source.size) ||
			                            (source.address < s.users[1] + s.users[2] && s.users[1] < source.address + source.size));
		});
		const bool image = s.users[2] != 0 && std::ranges::any_of(bindings.images, [&](const auto& bound) {
			if (!bound.image_id) return false;
			const auto address = context.GetTextureCache().GetImage(bound.image_id).info.data.address;
			return address == s.users[0] || address == s.users[1];
		});
		if (uses || image) {
			const auto text = fmt::format("{} marker {}\n", pixel ? "pixel" : "compute", GpuTime::CurrentMarkerText()) + Describe(context, bindings);
			{
				auto&            files = *GetFiles();
				std::scoped_lock lock(files.mutex);
				DataHeader       header;
				header.kind  = DataKind::Text;
				header.flip  = flip;
				header.hash  = hash;
				header.nth   = s.users_nth;
				header.index = 20;
				WriteData(files, header, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(text.data()), text.size()));
			}
			std::vector<Copy> copies;
			uint64_t          size = 0;
			s.users_rule.hash = hash;
			AddBuffers(bindings, s.users_rule, s.users_nth, false, copies, size);
			for (auto& copy: copies) copy.part.header.index += 1000;
			Save(context, copies, size);
		}
	}
	for (auto& rule: s.rules) {
		if (!pixel && rule.kind == RuleKind::DumpCompute && !rule.dump_marker.empty() && rule.frames != 0 &&
		    GpuTime::CurrentMarkerText() == rule.dump_marker) {
			rule.hash = hash;
		}
		if (rule.kind != (pixel ? RuleKind::DumpPixel : RuleKind::DumpCompute) || rule.hash != hash || rule.frames == 0 ||
		    (!rule.dump_marker.empty() && GpuTime::CurrentMarkerText() != rule.dump_marker)) {
			continue;
		}
		const auto nth = ++rule.seen;
		{
			const auto       text = Describe(context, bindings);
			auto&            files = *GetFiles();
			std::scoped_lock lock(files.mutex);
			DataHeader       header;
			header.kind = DataKind::Text;
			header.flip = g_flip.load(std::memory_order_relaxed) + 1;
			header.hash = hash;
			header.nth  = nth;
			WriteData(files, header, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(text.data()), text.size()));
		}
		std::vector<Copy> copies;
		uint64_t          size = 0;
		AddBuffers(bindings, rule, nth, false, copies, size);
		if (!pixel && rule.image_bytes != 0) {
			AddImages(context, bindings, rule, nth, false, copies, size);
		}
		if (hash == 0x55927d0d3d3fef47ull || hash == 0xc0826d613608a504ull) AddColliders(context, bindings, rule, nth, copies, size);
		Save(context, copies, size);
		s.dumping     = &rule;
		s.dumping_nth = nth;
		return;
	}
}

void SaveWritten(RenderContext& context, CommandBuffer& buffer, const PreparedBindings& bindings);

void BeforeDraw(RenderContext& context, CommandBuffer& buffer, uint64_t pixel_hash, const PreparedBindings& vertex, DrawSource args,
                DrawSource indices, const std::string& text) {
	auto& s = GetState();
	if (!Active() || s.dumping == nullptr || s.dumping->hash != pixel_hash || !vertex.runtime || !*vertex.runtime ||
	    &buffer != &context.GetCommandScheduler().Current()) {
		return;
	}
	const auto& rule = *s.dumping;
	std::vector<Copy> copies;
	uint64_t          size = 0;
	AddBuffers(vertex, rule, s.dumping_nth, false, copies, size);
	for (auto& copy: copies) copy.part.header.index += 100;
	const auto add = [&](const DrawSource& source, uint32_t index) {
		if (source.buffer == nullptr || source.size == 0) return;
		Copy copy;
		copy.source                = {source.buffer, source.offset, source.size};
		copy.part.at               = size;
		copy.part.header.kind      = DataKind::BufferBefore;
		copy.part.header.flip      = g_flip.load(std::memory_order_relaxed) + 1;
		copy.part.header.hash      = rule.hash;
		copy.part.header.nth       = s.dumping_nth;
		copy.part.header.index     = index;
		copy.part.header.full_size = source.size;
		copy.part.header.bytes     = std::min(source.size, rule.bytes);
		size += (copy.part.header.bytes + PartAlign - 1) / PartAlign * PartAlign;
		copies.push_back(std::move(copy));
	};
	add(args, 200);
	add(indices, 201);
	Save(context, copies, size);
	const auto       all   = text + Describe(context, vertex);
	auto&            files = *GetFiles();
	std::scoped_lock lock(files.mutex);
	DataHeader       header;
	header.kind  = DataKind::Text;
	header.flip  = g_flip.load(std::memory_order_relaxed) + 1;
	header.hash  = rule.hash;
	header.nth   = s.dumping_nth;
	header.index = 1;
	WriteData(files, header, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(all.data()), all.size()));
}

// The later vertex stages of the draw: buffers 400+ and 500+, images 40+ and 50+, texts 11 and 12.
void BeforeDrawStage(RenderContext& context, CommandBuffer& buffer, uint64_t pixel_hash, const PreparedBindings& stage, uint32_t number) {
	auto& s = GetState();
	if (!Active() || s.dumping == nullptr || s.dumping->hash != pixel_hash || !stage.runtime || !*stage.runtime ||
	    &buffer != &context.GetCommandScheduler().Current()) {
		return;
	}
	const auto&       rule = *s.dumping;
	std::vector<Copy> copies;
	uint64_t          size = 0;
	if (!s.stage_light || rule.bytes <= (uint64_t {1} << 20u)) AddBuffers(stage, rule, s.dumping_nth, false, copies, size);
	for (auto& copy: copies) copy.part.header.index += 300 + number * 100;
	const auto buffers = copies.size();
	if (rule.image_bytes != 0) AddImages(context, stage, rule, s.dumping_nth, false, copies, size);
	for (size_t i = buffers; i < copies.size(); i++) copies[i].part.header.index += 30 + number * 10;
	Save(context, copies, size);
	const auto       all   = fmt::format("shader {:016x}\n", stage.runtime->module->info.shader_hash) + Describe(context, stage);
	auto&            files = *GetFiles();
	std::scoped_lock lock(files.mutex);
	DataHeader       header;
	header.kind  = DataKind::Text;
	header.flip  = g_flip.load(std::memory_order_relaxed) + 1;
	header.hash  = rule.hash;
	header.nth   = s.dumping_nth;
	header.index = 10 + number;
	WriteData(files, header, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(all.data()), all.size()));
}

// Every draw below one marker, depth-only ones too: settings (text 30) and buffers (3000 + 100 per vertex stage).
void DrawUnder(RenderContext& context, CommandBuffer& buffer, std::span<const PreparedBindings> stages, uint64_t depth, const std::string& note) {
	auto& s = GetState();
	if (!Active() || s.draws_marker.empty() ||
	    (s.draws_marker[0] == '@' ? depth == 0 || s.draws_marker.find(fmt::format("{:x}", depth)) == std::string::npos
	                              : GpuTime::CurrentMarkerText() != s.draws_marker) ||
	    &buffer != &context.GetCommandScheduler().Current()) {
		return;
	}
	const auto flip = g_flip.load(std::memory_order_relaxed) + 1;
	if (flip != s.draws_flip) {
		if (s.draws_frames == 0) {
			s.draws_marker.clear();
			return;
		}
		s.draws_frames--;
		s.draws_flip = flip;
		s.draws_nth  = 0;
	}
	s.draws_nth++;
	for (uint32_t i = 0; i < stages.size(); i++) {
		if (!stages[i].runtime || !*stages[i].runtime) continue;
		std::vector<Copy> copies;
		uint64_t          size = 0;
		s.draws_rule.hash      = stages[i].runtime->module->info.shader_hash;
		AddBuffers(stages[i], s.draws_rule, s.draws_nth, false, copies, size);
		for (auto& copy: copies) copy.part.header.index += 3000 + i * 100;
		Save(context, copies, size);
		const auto       all   = note + fmt::format("marker {}\n", GpuTime::CurrentMarkerText()) + Describe(context, stages[i]);
		auto&            files = *GetFiles();
		std::scoped_lock lock(files.mutex);
		DataHeader       header;
		header.kind  = DataKind::Text;
		header.flip  = flip;
		header.hash  = s.draws_rule.hash;
		header.nth   = s.draws_nth;
		header.index = 30 + i;
		WriteData(files, header, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(all.data()), all.size()));
	}
}

void AfterShader(RenderContext& context, CommandBuffer& buffer, const PreparedBindings& bindings) {
	auto& s = GetState();
	SaveWritten(context, buffer, bindings);
	if (Active() && s.users[2] != 0 && s.trace_bytes != 0 && s.users_flip == g_flip.load(std::memory_order_relaxed) + 1 && bindings.runtime &&
	    *bindings.runtime && &buffer == &context.GetCommandScheduler().Current()) {
		const auto& program = bindings.runtime->module->info;
		for (const auto& resource: program.info.buffers) {
			if (!resource.written || resource.descriptor_index >= bindings.buffer_sources.size()) continue;
			const auto& source = bindings.buffer_sources[resource.descriptor_index];
			if ((source.address != s.users[0] && source.address != s.users[1]) || source.size < s.trace_from + s.trace_bytes) continue;
			const auto        held = context.GetBufferCache().ObtainBuffer(source.address + s.trace_from, s.trace_bytes, false);
			std::vector<Copy> copies(1);
			auto&             copy       = copies[0];
			copy.source                  = {held.first->Handle(), held.second, s.trace_bytes};
			copy.part.header.kind        = DataKind::BufferAfter;
			copy.part.header.flip        = s.users_flip;
			copy.part.header.hash        = program.shader_hash;
			copy.part.header.nth         = s.users_nth;
			copy.part.header.index       = 2000;
			copy.part.header.address     = source.address;
			copy.part.header.full_size   = s.trace_bytes;
			copy.part.header.bytes       = s.trace_bytes;
			Save(context, copies, s.trace_bytes);
			break;
		}
	}
	if (!Active() || s.dumping == nullptr || &buffer != &context.GetCommandScheduler().Current()) {
		return;
	}
	std::vector<Copy> copies;
	uint64_t          size = 0;
	const auto&       rule = *std::exchange(s.dumping, nullptr);
	AddBuffers(bindings, rule, s.dumping_nth, true, copies, size);
	if (rule.kind == RuleKind::DumpCompute && rule.image_bytes != 0) {
		AddImages(context, bindings, rule, s.dumping_nth, true, copies, size);
	}
	Save(context, copies, size);
}

bool StageFrame(State& s) {
	if (!Active() || s.stage_step == 0) return false;
	const auto flip = g_flip.load(std::memory_order_relaxed) + 1;
	if (flip != s.stage_flip) {
		if (s.stage_frames == 0) {
			s.stage_step = 0;
			return false;
		}
		s.stage_frames--;
		s.stage_flip   = flip;
		s.stage_nth    = 0;
		s.stage_marker = UINT32_MAX;
	}
	return true;
}

void SaveAfterDraw(RenderContext& context, CommandBuffer& buffer, Image& image, uint64_t pixel_hash, const PreparedBindings& pixel) {
	auto& s = GetState();
	if (Active() && s.dumping != nullptr && s.dumping->hash == pixel_hash && s.dumping->image_bytes != 0 &&
	    &buffer == &context.GetCommandScheduler().Current()) {
		const auto&                   rule = *std::exchange(s.dumping, nullptr);
		std::vector<Copy>             copies;
		uint64_t                      size = 0;
		std::vector<ImageHeap::Held>  held;
		const auto                    text = s.stage_light ? std::string() : context.GetImageHeap().Report(held);
		AddImages(context, pixel, rule, s.dumping_nth, false, copies, size);
		DataHeader header;
		header.flip = g_flip.load(std::memory_order_relaxed) + 1;
		header.hash = rule.hash;
		header.nth  = s.dumping_nth;
		for (uint32_t i = 0; i < held.size() && i < 32; i++) {
			Copy copy;
			copy.source                = {held[i].buffer, 0, held[i].size};
			copy.part.at               = size;
			copy.part.header           = header;
			copy.part.header.kind      = DataKind::BufferBefore;
			copy.part.header.index     = 300 + i;
			copy.part.header.full_size = held[i].size;
			copy.part.header.bytes     = std::min(held[i].size, rule.bytes);
			size += (copy.part.header.bytes + PartAlign - 1) / PartAlign * PartAlign;
			copies.push_back(std::move(copy));
		}
		Save(context, copies, size);
		auto&            files = *GetFiles();
		std::scoped_lock lock(files.mutex);
		header.kind  = DataKind::Text;
		header.index = 2;
		WriteData(files, header, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(text.data()), text.size()));
	}
	if (s.stage_draw == 0 || pixel_hash != s.stage_draw || !StageFrame(s)) return;
	SavePicture(context, buffer, image, pixel_hash, s.stage_step, ++s.stage_nth, 2);
	if (s.stage_light && pixel.images.size() > 6 && pixel.images[6].image_id) {
		SavePicture(context, buffer, context.GetTextureCache().GetImage(pixel.images[6].image_id), pixel_hash, s.stage_step, ++s.stage_nth, 4);
	}
}

void SaveBeforeDraw(RenderContext& context, CommandBuffer& buffer, Image& image, uint64_t pixel_hash) {
	auto& s = GetState();
	if (!s.stage_light || pixel_hash != s.stage_draw || !StageFrame(s)) return;
	SavePicture(context, buffer, image, pixel_hash, s.stage_step, ++s.stage_nth, 3);
}

void SaveWritten(RenderContext& context, CommandBuffer& buffer, const PreparedBindings& bindings) {
	auto& s = GetState();
	if (s.stage_light || !bindings.runtime || !*bindings.runtime || !StageFrame(s)) return;
	const auto& program = bindings.runtime->module->info;
	const auto  hash    = program.shader_hash;
	bool        any     = false;
	for (uint32_t i = 0; i < bindings.images.size() && i < program.info.images.size(); i++) {
		if (!bindings.images[i].image_id || !program.info.images[i].written) continue;
		auto& image = context.GetTextureCache().GetImage(bindings.images[i].image_id);
		if (image.info.extent.width < 640 || image.info.extent.height < 360 || image.info.extent.depth != 1) continue;
		SavePicture(context, buffer, image, hash, s.stage_step, ++s.stage_nth, 1);
		any = true;
	}
	if (any && std::ranges::find(s.stage_shaders, hash) == s.stage_shaders.end()) {
		s.stage_shaders.push_back(hash);
		Log(fmt::format("C {:016x} {}\n", hash, GpuTime::CurrentMarkerText()));
		const auto       text = Describe(context, bindings);
		auto&            files = *GetFiles();
		std::scoped_lock lock(files.mutex);
		DataHeader       header;
		header.kind = DataKind::Text;
		header.flip = g_flip.load(std::memory_order_relaxed) + 1;
		header.hash = hash;
		WriteData(files, header, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(text.data()), text.size()));
	}
}

void SaveStage(RenderContext& context, CommandBuffer& buffer, Image& image) {
	auto& s = GetState();
	if (s.stage_light || !StageFrame(s)) return;
	const auto marker = GpuTime::CurrentMarker();
	if (marker == s.stage_marker || image.info.extent.width < 640 || image.info.extent.height < 360) return;
	s.stage_marker = marker;
	if (std::ranges::find(s.stage_named, marker) == s.stage_named.end()) {
		s.stage_named.push_back(marker);
		Log(fmt::format("M {} {}\n", marker, GpuTime::CurrentMarkerText()));
	}
	SavePicture(context, buffer, image, 0x5700000000000000ull | marker, s.stage_step, ++s.stage_nth);
}

void SavePicture(RenderContext& context, CommandBuffer& buffer, Image& image, uint64_t hash, uint32_t wanted, uint32_t nth, uint32_t index) {
	const auto step = wanted != 0 ? wanted : GetState().picture_step;
	if (!Active() || step == 0 || &buffer != &context.GetCommandScheduler().Current()) {
		return;
	}
	const auto& info = image.info;
	if (info.IsDepth() || info.samples != 1 || info.IsBlock() || info.bytes_per_block == 0) {
		return;
	}
	const auto size = info.LinearSize();
	if (!Reserve(size)) {
		return;
	}
	const auto copies = info.BufferCopies(0);
	auto       host   = TakeBuffer(context, size);
	image.Download(copies, host->Handle(), 0, size);
	DataHeader header;
	header.kind      = DataKind::Picture;
	header.nth       = nth;
	header.index     = index;
	header.hash      = hash;
	header.flip      = g_flip.load(std::memory_order_relaxed) + 1;
	header.address   = info.data.address;
	header.full_size = size;
	header.format    = static_cast<uint32_t>(info.pixel_format);
	header.extra0    = static_cast<uint32_t>(info.guest_format);
	header.extra1    = info.bytes_per_block;
	const auto width  = info.extent.width;
	const auto height = info.extent.height;
	const auto row    = copies.empty() || copies[0].bufferRowLength == 0 ? width : copies[0].bufferRowLength;
	const auto texel  = info.bytes_per_block;
	WhenDone(context, std::move(host), size,
	         [header, step, width, height, row, texel](Files& files, std::span<const uint8_t> bytes) mutable {
		         std::vector<uint8_t> small;
		         header.width  = (width + step - 1) / step;
		         header.height = (height + step - 1) / step;
		         small.reserve(size_t {header.width} * header.height * texel);
		         for (uint32_t y = 0; y < height; y += step) {
			         for (uint32_t x = 0; x < width; x += step) {
				         const auto at = (uint64_t {y} * row + x) * texel;
				         if (at + texel > bytes.size()) {
					         small.resize(small.size() + texel);
				         } else {
					         small.insert(small.end(), bytes.begin() + static_cast<ptrdiff_t>(at),
					                      bytes.begin() + static_cast<ptrdiff_t>(at + texel));
				         }
			         }
		         }
		         WriteData(files, header, small);
	         });
}

void AtFlip(uint64_t flip) {
	auto& s = GetState();
	if (Active()) {
		Log(fmt::format("F {} {} {} {} {}\n", flip, NowUs(), std::exchange(s.skipped_draws, 0),
		                std::exchange(s.skipped_dispatches, 0), g_dropped.exchange(0, std::memory_order_relaxed)));
	}
	g_flip.store(flip, std::memory_order_relaxed);
	if (g_waits.load(std::memory_order_relaxed)) PrintWaits();
	if (g_serial.load(std::memory_order_relaxed)) PrintSerial();
	for (auto& rule: s.rules) {
		const bool dump = rule.kind == RuleKind::DumpCompute || rule.kind == RuleKind::DumpPixel;
		if (dump && rule.seen != 0 && rule.frames != 0 && rule.frames != UINT32_MAX) rule.frames--;
		rule.seen = 0;
	}
	s.dumping = nullptr;
	std::error_code error;
	if (std::filesystem::exists(RulesName, error)) {
		std::ifstream     file(RulesName, std::ios::binary);
		const std::string contents {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
		if (!contents.empty() && contents != s.contents) {
			s.contents = contents;
			s.present  = true;
			ReadRules(s, contents);
			g_active.store(true, std::memory_order_relaxed);
		}
	} else if (s.present) {
		s.present = false;
		s.contents.clear();
		ClearRules(s);
		g_active.store(false, std::memory_order_relaxed);
		CloseFiles();
	}
}

}

#endif
