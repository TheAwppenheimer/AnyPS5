#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include "common/logging/log.h"
#include "common/hostStats.h"
#include "common/parallelFor.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/graphicContext.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fmt/format.h>
#include <ranges>
#include <string_view>

namespace Libs::Graphics {

#if defined(ANYPS5_KYTY)
namespace {

size_t WarmUpThreads(size_t jobs) {
	return std::max<size_t>(1, std::min<size_t>(Common::ParallelThreads(), jobs));
}

bool WarmUpSharedCache(const GraphicContext& graphics) {
	constexpr uint32_t NvidiaVendor = 0x10deu;
	if (const char* value = std::getenv("KYTY_SHADER_CACHE_SHARED"); value != nullptr) {
		return std::string_view(value) == "1";
	}
	return graphics.GetPhysicalDeviceProperties().vendorID != NvidiaVendor;
}

}
#endif

ShaderStoreWriter::ShaderStoreWriter() {
	m_thread = std::jthread([this](std::stop_token stop) {
		std::unique_lock lock(m_mutex);
		while (m_ready.wait(lock, stop, [this] { return !m_jobs.empty(); })) {
			const auto job = std::move(m_jobs.front());
			m_jobs.pop();
			lock.unlock();
			job();
			lock.lock();
		}
	});
}

void ShaderStoreWriter::Post(Common::UniqueFunction<void>&& job) {
	{
		std::scoped_lock lock(m_mutex);
		m_jobs.push(std::move(job));
	}
	m_ready.notify_one();
}

void PipelineCache::WarmUp(const std::filesystem::path& path,
                           [[maybe_unused]] bool driver_cache_restored) {
	AssumeProgramsConfined();
	if (path.empty()) {
		return;
	}
	const auto stamp  = ShaderStoreBuildStamp();
	const auto header = StoreHeader(m_graphics, stamp);
	if (header.empty()) {
		return;
	}
	const auto           start = std::chrono::steady_clock::now();
	std::vector<uint8_t> bytes;
	bool read_store = false;
	const bool existed = Common::File::IsFileExisting(path);
	if (Common::File file; existed && file.Open(path, Common::File::Mode::Read)) {
		bytes.resize(file.Size());
		uint32_t read = 0;
		file.Read(bytes.data(), static_cast<uint32_t>(bytes.size()), &read);
		read_store = read == bytes.size();
		bytes.resize(read);
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: compiling shaders and pipelines from {} ({:.1f} MB) with {} threads\n",
	    Common::PathToString(path), static_cast<double>(bytes.size()) / 1'000'000.0,
	    Common::ParallelThreads()));

#if defined(KYTY_LIVE_TEST)
	Log::WriteToConsoleAndLog(fmt::format("[ram] store read: {} MiB\n", Common::PrivateMemory() >> 20u));
#endif
	const auto kept = RestoreStoreRecords(bytes, header, path);
#if defined(KYTY_LIVE_TEST)
	{
		uint64_t insts = 0, memory = 0, sources = 0, blocks = 0, reads = 0, code = 0, phis = 0, info = 0, spec = 0, modules = 0, snap = 0;
		for (const auto& program: m_program_cache | std::views::values) {
			const auto& plan = program.resource_plan;
			insts += plan.value_storage.size() * (sizeof(ShaderRecompiler::IR::Inst) + 16);
			memory += plan.memory_info.capacity() * sizeof(plan.memory_info[0]);
			sources += plan.descriptor_sources.capacity() * sizeof(plan.descriptor_sources[0]);
			blocks += plan.control_flow.capacity() * sizeof(plan.control_flow[0]);
			reads += plan.srt_reads.capacity() * sizeof(plan.srt_reads[0]);
			phis += plan.control_phi_predecessors.size() * 64;
			info += sizeof(program);
			snap += program.resources.flattened_srt.capacity() * 4;
			for (const auto& module: program.modules) {
				modules += sizeof(module);
				spec += module.specialization.buffers.capacity() * sizeof(module.specialization.buffers[0]) +
				        module.specialization.images.capacity() * sizeof(module.specialization.images[0]);
			}
		}
		Log::WriteToConsoleAndLog(fmt::format(
		    "[ram] store restored: {} MiB | programs {} of {} bytes = {}, instructions of {} bytes = {}, memory info {}, descriptor sources {}, blocks {}, "
		    "reads {}, phis {}, snapshots {}, modules of {} bytes = {}, specializations {} MiB\n", Common::PrivateMemory() >> 20u, m_program_cache.size(),
		    sizeof(Program), info >> 20u, sizeof(ShaderRecompiler::IR::Inst), insts >> 20u, memory >> 20u, sources >> 20u, blocks >> 20u, reads >> 20u,
		    phis >> 20u, snap >> 20u, sizeof(ShaderModule), modules >> 20u, spec >> 20u));
	}
#endif
	if (kept == 0 && existed) {
		const auto reason = read_store ? StoreMismatch(bytes, header, stamp) : "could not read the store";
		Log::WriteToConsoleAndLog(fmt::format("Shader cache: replacing {}: {}\n", Common::PathToString(path), reason));
	}
	m_store.Open(path, header, kept);
	const auto modules = MapModules();
#if defined(ANYPS5_KYTY)
	DumpStoredVersions();
	ChooseStartSet(modules);
	size_t left_out = 0;
	const bool shared = WarmUpSharedCache(m_graphics);
	const bool lookup = driver_cache_restored && !shared && m_graphics.pipeline_cache_lookup_enabled;
	std::vector<std::function<void(vk::PipelineCache)>> jobs;
	jobs.reserve(m_graphics_pipelines.size() + modules.size());
	for (auto& node: m_graphics_pipelines) {
		std::array<const ShaderModule*, 4> stages {};
		bool                               known = true;
		for (size_t i = 0; i < stages.size() && known; i++) {
			const auto found = modules.find(node.first.stage_ids[i]);
			known            = found != modules.end();
			stages[i]        = known ? found->second : nullptr;
		}
		if (!known) {
			continue;
		}
		const auto at_start = StoredPipelineAtStart(stages, driver_cache_restored);
		if (at_start != AtStart::Create) {
			m_stored_pipelines.insert(GraphicsPipelineKeyHash {}(node.first));
			left_out++;
		}
		if (at_start != AtStart::Skip) {
			jobs.emplace_back([this, stages, at_start, &node](vk::PipelineCache cache) {
				CreatePipelineInternal(m_graphics, node.second, node.first, stages, cache);
				if (at_start == AtStart::Compile) DestroyPipeline(m_graphics, node.second);
			});
		}
	}
	for (const auto* module: modules | std::views::values) {
		if (module != nullptr && module->info.stage == ShaderType::Compute) {
			const auto at_start = StoredPipelineAtStart({&module, 1}, driver_cache_restored);
			if (at_start != AtStart::Create) left_out++;
			if (at_start == AtStart::Skip) continue;
			if (at_start == AtStart::Compile) {
				jobs.emplace_back([this, module](vk::PipelineCache cache) {
					Pipeline pipeline;
					CreatePipelineInternal(m_graphics, pipeline, *module, cache);
					DestroyPipeline(m_graphics, pipeline);
				});
				continue;
			}
			module->pipeline_requested = true;
			auto& pipeline = m_compute_pipelines[module->id];
			if (!lookup || !FindComputePipeline(m_graphics, pipeline, *module, m_driver_cache)) {
				jobs.emplace_back([this, module, &pipeline](vk::PipelineCache cache) {
					CreatePipelineInternal(m_graphics, pipeline, *module, cache);
				});
			}
		}
	}
	const auto                     threads = WarmUpThreads(jobs.size());
	std::vector<vk::PipelineCache> caches(threads);
	for (auto& cache: caches) {
		const vk::PipelineCacheCreateInfo create {};
		if (shared || m_graphics.device.createPipelineCache(&create, nullptr, &cache) != vk::Result::eSuccess) {
			cache = m_driver_cache;
		}
	}
	std::atomic_size_t next = 0;
	const auto         work = [&](size_t thread) {
		for (auto i = next++; i < jobs.size(); i = next++) {
			jobs[i](caches[thread]);
		}
	};
	{
		std::optional<GuestClockHold> clock_hold;
		if (!jobs.empty()) {
			clock_hold.emplace();
		}
		std::vector<std::jthread> helpers;
		for (size_t thread = 1; thread < threads; thread++) {
			helpers.emplace_back(work, thread);
		}
		work(0);
	}
	std::vector<vk::PipelineCache> merged;
	for (const auto cache: caches) {
		if (cache != m_driver_cache && cache != nullptr) {
			merged.push_back(cache);
		}
	}
	if (m_driver_cache != nullptr && !merged.empty() &&
	    m_graphics.device.mergePipelineCaches(m_driver_cache, static_cast<uint32_t>(merged.size()),
	                                          merged.data()) != vk::Result::eSuccess) {
		Log::WriteToConsoleAndLog("Shader cache: the per-thread pipeline caches could not be merged\n");
	}
	for (const auto cache: merged) {
		m_graphics.device.destroyPipelineCache(cache, nullptr);
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: {} pipelines created on {} threads, {}, stamp {:016x}\n", jobs.size(), threads,
	    shared ? "one shared pipeline cache" : "one pipeline cache per thread", stamp));
#else
	std::vector<Common::UniqueFunction<void>> jobs;
	jobs.reserve(m_graphics_pipelines.size() + modules.size());
	for (auto& node: m_graphics_pipelines) {
		jobs.emplace_back([this, &modules, &node] {
			CreateGraphicsPipeline(node.second, node.first, modules);
		});
	}
	for (const auto* module: modules | std::views::values) {
		if (module != nullptr && module->info.stage == ShaderType::Compute) {
			jobs.emplace_back([this, module, &pipeline = m_compute_pipelines[module->id]] {
				CreatePipelineInternal(m_graphics, pipeline, *module, m_driver_cache);
			});
		}
	}
	{
		std::optional<GuestClockHold> clock_hold;
		if (!jobs.empty()) {
			clock_hold.emplace();
		}
		Common::ParallelFor(jobs.size(), [&](size_t i) { jobs[i](); });
	}
#endif
#if defined(KYTY_LIVE_TEST)
	Log::WriteToConsoleAndLog(fmt::format("[ram] pipelines created: {} MiB\n", Common::PrivateMemory() >> 20u));
#endif
	std::erase_if(m_graphics_pipelines,
	              [](const auto& entry) { return entry.second.pipeline == nullptr; });
	if (!m_graphics_pipelines.empty() || !m_compute_pipelines.empty()) {
		CheckpointDriverCache();
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: loaded {} programs, {} modules, {} pipelines in {} ms\n",
	    m_program_cache.size(), modules.size() - 1,
	    m_graphics_pipelines.size() + m_compute_pipelines.size(),
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
	                                                          start)
	        .count()));
#if defined(ANYPS5_KYTY)
	if (left_out != 0) {
		Log::WriteToConsoleAndLog(
		    fmt::format("Shader cache: {} more pipelines of the store wait for their first use, to save card memory\n", left_out));
	}
#endif
}

#if defined(ANYPS5_KYTY)
// KYTY_DUMP_VERSIONS=<file>: the inputs that tell the stored versions of a shader apart, for shaders with 4 or more.
void PipelineCache::DumpStoredVersions() const {
	const char* path = std::getenv("KYTY_DUMP_VERSIONS");
	if (path == nullptr) return;
	std::FILE* out = std::fopen(path, "w");
	if (out == nullptr) return;
	for (const auto& program: m_program_cache | std::views::values) {
		if (program.modules.size() < 4u) continue;
		for (const auto& module: program.modules) {
			const auto& spec = module.specialization;
			fmt::print(out, "M {:016x} {} {:016x}\n", module.info.shader_hash, static_cast<uint32_t>(module.info.stage),
			           module.id);
			for (size_t i = 0; i < spec.buffers.size(); ++i) {
				const auto& v = spec.buffers[i];
				fmt::print(out, "B {} s{:x} f{} w{:x} z{} e{} r{} o{} n{}\n", i, v.packed_stride, static_cast<uint32_t>(v.descriptor_format),
				           v.descriptor_swizzle, v.zero_stride_oob, v.scalar_empty, static_cast<int32_t>(v.indirect_root),
				           v.indirect_mapping_offset, v.indirect_search_iterations);
			}
			for (size_t i = 0; i < spec.images.size(); ++i) {
				const auto& v = spec.images[i];
				fmt::print(out, "I {} c{} d{} m{} f{} w{:x} g{} r{} o{} n{} t{} k{} p{} x{:x} cube{} sd{} fm{} h{}\n", i,
				           static_cast<uint32_t>(v.numeric_class), static_cast<uint32_t>(v.dimension), v.mip_count,
				           static_cast<uint32_t>(v.conversion_format), v.shader_swizzle, static_cast<uint32_t>(v.srgb_decode),
				           static_cast<int32_t>(v.indirect_root), v.indirect_mapping_offset, v.indirect_search_iterations,
				           static_cast<int32_t>(v.table), v.table_capacity, v.table_mapping_offset, v.table_entry_mask, v.cube,
				           v.skip_degamma, v.fmask, v.heap);
			}
			for (size_t i = 0; i < spec.samplers.size(); ++i) {
				const auto& v = spec.samplers[i];
				fmt::print(out, "S {} r{} o{} n{}\n", i, static_cast<int32_t>(v.indirect_root), v.indirect_mapping_offset,
				           v.indirect_search_iterations);
			}
		}
	}
	std::fclose(out);
}
#endif

PipelineCache::ModuleMap PipelineCache::MapModules() const {
	ModuleMap modules {{0, nullptr}};
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			modules.emplace(module.id, &module);
			if (module.plain != nullptr) {
				modules.emplace(module.plain->id, module.plain.get());
			}
		}
	}
	return modules;
}

bool PipelineCache::CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
                                           const ModuleMap& modules) {
	std::array<const ShaderModule*, 4> stages {};
	for (size_t i = 0; i < stages.size(); i++) {
		const auto found = modules.find(key.stage_ids[i]);
		if (found == modules.end()) {
			return false;
		}
		stages[i] = found->second;
	}
	CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_cache);
	return true;
}

}
