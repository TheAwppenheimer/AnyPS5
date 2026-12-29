#include "graphics/host_gpu/renderer/liveTest.h"

#if defined(KYTY_LIVE_TEST)

#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/checkOutputs.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/gpuTime.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"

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

enum class RuleKind : uint8_t { SkipCompute, SkipVertex, SkipPixel, SkipMarker, SkipTarget, DumpCompute, DumpPixel };

struct Rule {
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
std::atomic<uint64_t> g_watch_begin {0};
std::atomic<uint64_t> g_watch_end {0};
std::atomic<bool>     g_reload {false};
std::atomic<uint32_t> g_split {0};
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
	bool     ordered = false;
	bool     finish  = false;
	bool     shared  = false;
	bool     planes  = false;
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
		} else if (words[0] == "textures") {
			g_texture_list.store(true, std::memory_order_relaxed);
		} else if (words[0] == "reload") {
			g_reload.store(true, std::memory_order_relaxed);
		} else if (words[0] == "split") {
			split = static_cast<uint32_t>(Number(words, 1, 1));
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
			rule.hash        = Number(words, 2, 0, 16);
			rule.bytes       = Number(words, 3, 256) << 10u;
			rule.image_bytes = Number(words, 4, 0) << 10u;
			rule.frames      = static_cast<uint32_t>(Number(words, 5, UINT32_MAX));
			rule.rows        = static_cast<uint32_t>(Number(words, 6, 0));
			s.rules.push_back(rule);
		}
	}
	g_ordered.store(ordered, std::memory_order_relaxed);
	g_finish.store(finish, std::memory_order_relaxed);
	g_shared_stencil.store(shared, std::memory_order_relaxed);
	g_plane_log.store(planes, std::memory_order_relaxed);
	g_split.store(split, std::memory_order_relaxed);
	Log(fmt::format("R {} {} {}\n", g_flip.load(std::memory_order_relaxed) + 1, NowUs(), text));
}

void ClearRules(State& s) {
	s.rules.clear();
	s.dumping      = nullptr;
	s.picture_step = 0;
	g_ordered.store(false, std::memory_order_relaxed);
	g_finish.store(false, std::memory_order_relaxed);
	g_shared_stencil.store(false, std::memory_order_relaxed);
	g_plane_log.store(false, std::memory_order_relaxed);
	g_watch_end.store(0, std::memory_order_relaxed);
	g_split.store(0, std::memory_order_relaxed);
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

bool TakeTextureList() {
	return g_texture_list.load(std::memory_order_relaxed) && g_texture_list.exchange(false, std::memory_order_relaxed);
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

void BeforeShader(RenderContext& context, CommandBuffer& buffer, uint64_t hash, bool pixel,
                  const PreparedBindings& bindings) {
	if (!Active() || !bindings.runtime || !*bindings.runtime ||
	    &buffer != &context.GetCommandScheduler().Current()) {
		return;
	}
	auto& s   = GetState();
	s.dumping = nullptr;
	for (auto& rule: s.rules) {
		if (rule.kind != (pixel ? RuleKind::DumpPixel : RuleKind::DumpCompute) || rule.hash != hash || rule.frames == 0) {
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
		Save(context, copies, size);
		s.dumping     = &rule;
		s.dumping_nth = nth;
		return;
	}
}

void AfterShader(RenderContext& context, CommandBuffer& buffer, const PreparedBindings& bindings) {
	auto& s = GetState();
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

void SavePicture(RenderContext& context, CommandBuffer& buffer, Image& image) {
	const auto step = GetState().picture_step;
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
