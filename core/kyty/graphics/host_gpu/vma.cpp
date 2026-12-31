#include "graphics/host_gpu/vulkanCommon.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <condition_variable>
#include <cstdlib>
#include <fmt/format.h>
#include <mutex>
#include <thread>
#include <vector>

namespace Libs::Graphics {

namespace {

struct RecycledImage {
	vk::ImageCreateInfo create;
	VkImage             image      = VK_NULL_HANDLE;
	VmaAllocation       allocation = nullptr;
	uint64_t            size       = 0;
};

constexpr size_t   RecycledImagesMax     = 32;
constexpr uint64_t RecycledImageBytesMax = 256ull * 1024 * 1024;

std::mutex                 g_recycled_mutex;
std::vector<RecycledImage> g_recycled;
uint64_t                   g_recycled_bytes = 0;

bool Recyclable(const vk::ImageCreateInfo& create) {
	return create.pNext == nullptr && create.tiling == vk::ImageTiling::eOptimal &&
	       create.sharingMode == vk::SharingMode::eExclusive &&
	       create.initialLayout == vk::ImageLayout::eUndefined;
}

bool SameCreateInfo(const vk::ImageCreateInfo& a, const vk::ImageCreateInfo& b) {
	return a.flags == b.flags && a.imageType == b.imageType && a.format == b.format &&
	       a.extent == b.extent && a.mipLevels == b.mipLevels && a.arrayLayers == b.arrayLayers &&
	       a.samples == b.samples && a.usage == b.usage;
}

class ImageGraveyard {
public:
	ImageGraveyard() = default;
	~ImageGraveyard() {
		Flush();
		{
			std::lock_guard lock(m_mutex);
			m_stop = true;
		}
		m_wake.notify_one();
		if (m_thread.joinable()) {
			m_thread.join();
		}
	}
	ImageGraveyard(const ImageGraveyard&)            = delete;
	ImageGraveyard& operator=(const ImageGraveyard&) = delete;

	void Push(VmaAllocator allocator, VkImage image, VmaAllocation allocation, std::vector<VmaAllocation> added = {}) {
		{
			std::lock_guard lock(m_mutex);
			if (!m_thread.joinable()) {
				m_thread = std::thread([this] { Run(); });
			}
			m_items.push_back({allocator, image, allocation, std::move(added)});
		}
		m_wake.notify_one();
	}

	void Flush() {
		std::unique_lock lock(m_mutex);
		m_idle.wait(lock, [this] { return m_items.empty() && !m_busy; });
	}

private:
	struct Item {
		VmaAllocator  allocator;
		VkImage       image;
		VmaAllocation allocation;
		std::vector<VmaAllocation> added;
	};

	void Run() {
		std::vector<Item> batch;
		std::unique_lock  lock(m_mutex);
		for (;;) {
			m_wake.wait(lock, [this] { return m_stop || !m_items.empty(); });
			if (m_items.empty()) {
				return;
			}
			batch.swap(m_items);
			m_busy = true;
			lock.unlock();
			for (const auto& item: batch) {
				vmaDestroyImage(item.allocator, item.image, item.allocation);
				for (const auto added: item.added) {
					vmaFreeMemory(item.allocator, added);
				}
			}
			batch.clear();
			lock.lock();
			m_busy = false;
			m_idle.notify_all();
		}
	}

	std::mutex              m_mutex;
	std::condition_variable m_wake;
	std::condition_variable m_idle;
	std::vector<Item>       m_items;
	bool                    m_busy = false;
	bool                    m_stop = false;
	std::thread             m_thread;
};

ImageGraveyard& Graveyard() {
	static ImageGraveyard graveyard;
	return graveyard;
}

void DestroyRecycledImages(VmaAllocator allocator) {
	Graveyard().Flush();
	std::lock_guard lock(g_recycled_mutex);
	for (const auto& entry: g_recycled) {
		vmaDestroyImage(allocator, entry.image, entry.allocation);
	}
	g_recycled.clear();
	g_recycled_bytes = 0;
}

constexpr uint64_t MiB = 1024ull * 1024;

struct PlacementRule {
	float    priority;
	uint64_t block;
	uint64_t own_from;       // from this size on an allocation of its own, which the system moves on its own
	uint64_t own_if_better;  // the same when the driver prefers it, as for compressed targets
};
// By MemoryClass.
constexpr std::array<PlacementRule, 3> PlacementRules {{
    {.priority = 0.4f, .block = 32 * MiB, .own_from = 12 * MiB, .own_if_better = 12 * MiB},
    {.priority = 0.9f, .block = 16 * MiB, .own_from = 4 * MiB, .own_if_better = MiB / 2},
    {.priority = 1.0f, .block = 32 * MiB, .own_from = 4 * MiB, .own_if_better = 4 * MiB},
}};

std::atomic<uint64_t> g_sparse_made {0};
std::atomic<uint64_t> g_sparse_spared {0};
std::atomic<uint64_t> g_sparse_added {0};

}

bool GraphicContext::MemoryPoolsWanted() {
	static const bool wanted = [] {
		const char* value = std::getenv("KYTY_MEMORY_POOLS");
		return value == nullptr || value[0] != '0';
	}();
	return wanted;
}

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions = &functions;
	info.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	if (memory_budget_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	}
	if (memory_priority_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_PRIORITY_BIT;
	}
	info.preferredLargeHeapBlockSize = 64ull * 1024 * 1024;

	const auto result = static_cast<vk::Result>(vmaCreateAllocator(&info, &allocator));
	if (result != vk::Result::eSuccess) {
		LOGF("vmaCreateAllocator failed: %s\n", vk::to_string(result).c_str());
		return false;
	}
	return true;
}

void GraphicContext::DestroyAllocator() {
	if (allocator == nullptr) {
		return;
	}
	DestroyRecycledImages(allocator);
	for (const auto& [key, pool]: m_memory_pools) {
		vmaDestroyPool(allocator, pool);
	}
	m_memory_pools.clear();
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
}

void GraphicContext::LogMemoryBudget() const {
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}

	const auto& properties = physical_device_memory_properties;
	VmaBudget   budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		LOGF("VMA heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
		     ", blocks=%" PRIu64 "\n",
		     i, static_cast<uint64_t>(budgets[i].usage), static_cast<uint64_t>(budgets[i].budget),
		     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
		     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
	}
}

uint64_t GraphicContext::GetDeviceMemoryUsage() const {
	if (m_memory_override_enabled) {
		return m_memory_usage_override;
	}
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		if (!discrete || device_local) {
			usage += budgets[heap].usage;
		}
	}
	return usage;
}

uint32_t GraphicContext::GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const auto count = physical_device_memory_properties.memoryHeapCount;
	for (uint32_t heap = 0; heap < count; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		heaps[heap] = {.usage        = budgets[heap].usage,
		               .budget       = budgets[heap].budget,
		               .allocations  = budgets[heap].statistics.allocationCount,
		               .device_local = static_cast<bool>(properties.flags &
		                                                 vk::MemoryHeapFlagBits::eDeviceLocal)};
	}
	return count;
}

uint64_t GraphicContext::GetTotalMemoryBudget() const {
	if (m_memory_override_enabled) {
		return m_memory_budget_override;
	}
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t budget = 0;
	uint64_t local  = 0;
	uint64_t usage  = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		const bool  device_local =
		    static_cast<bool>(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
		if (device_local) {
			local += properties.size;
		}
		if (!discrete || device_local) {
			budget += CanReportMemoryUsage() ? budgets[heap].budget : properties.size;
			usage += CanReportMemoryUsage() ? budgets[heap].usage : 0;
		}
	}
	if (discrete) {
		return budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
	}
	constexpr uint64_t system_reserve = 8ull * 1024 * 1024 * 1024;
	const auto         available      = budget > usage ? budget - usage : uint64_t {0};
	return std::max(local, available > system_reserve ? available - system_reserve : uint64_t {0});
}

// Shared blocks have a fixed size, so VMA adds one whether or not the process is over its budget. In its default pools every allocation
// made over budget gets memory of its own, thousands for the small images of an open world, each rounded up to a page of the card.
vk::Result GraphicContext::PlaceOnCard(const vk::MemoryRequirements2& requirements, MemoryClass memory_class,
                                       VkBuffer buffer, VkImage image, VmaAllocation& allocation) {
	const auto& rule      = PlacementRules[static_cast<size_t>(memory_class)];
	const auto& needed    = requirements.memoryRequirements;
	const auto* dedicated = static_cast<const vk::MemoryDedicatedRequirements*>(requirements.pNext);

	VmaAllocationCreateInfo create {};
	create.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	create.priority      = rule.priority;
	uint32_t type        = 0;
	auto     result = static_cast<vk::Result>(vmaFindMemoryTypeIndex(allocator, needed.memoryTypeBits, &create, &type));
	if (result != vk::Result::eSuccess) {
		return result;
	}
	create.memoryTypeBits = 1u << type;
	if (dedicated->requiresDedicatedAllocation || needed.size >= rule.own_from ||
	    (dedicated->prefersDedicatedAllocation && needed.size >= rule.own_if_better)) {
		create.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	} else {
		result = FindMemoryPool(type, memory_class, create.pool);
		if (result != vk::Result::eSuccess) {
			return result;
		}
	}
	if (image != VK_NULL_HANDLE) {
		result = static_cast<vk::Result>(vmaAllocateMemoryForImage(allocator, image, &create, &allocation, nullptr));
	} else {
		result = static_cast<vk::Result>(vmaAllocateMemoryForBuffer(allocator, buffer, &create, &allocation, nullptr));
	}
	if (result != vk::Result::eSuccess) {
		allocation = nullptr;
		return result;
	}
	result = static_cast<vk::Result>(image != VK_NULL_HANDLE ? vmaBindImageMemory(allocator, allocation, image)
	                                                         : vmaBindBufferMemory(allocator, allocation, buffer));
	if (result != vk::Result::eSuccess) {
		vmaFreeMemory(allocator, allocation);
		allocation = nullptr;
	}
	return result;
}

vk::Result GraphicContext::CreateDeviceBuffer(const vk::BufferCreateInfo& info, VkBuffer& buffer,
                                              VmaAllocation& allocation) {
	if (!MemoryPoolsWanted()) {
		return vk::Result::eErrorFeatureNotPresent;
	}
	vk::Buffer native;
	auto       result = device.createBuffer(&info, nullptr, &native);
	if (result != vk::Result::eSuccess) {
		return result;
	}
	vk::MemoryDedicatedRequirements       dedicated {};
	vk::MemoryRequirements2               requirements {.pNext = &dedicated};
	const vk::BufferMemoryRequirementsInfo2 query {.buffer = native};
	device.getBufferMemoryRequirements2(&query, &requirements);
	result = PlaceOnCard(requirements, MemoryClass::Buffers, native, VK_NULL_HANDLE, allocation);
	if (result != vk::Result::eSuccess) {
		device.destroyBuffer(native, nullptr);
		return result;
	}
	buffer = native;
	return result;
}

vk::Result GraphicContext::CreateDeviceImage(const vk::ImageCreateInfo& info, VkImage& image,
                                             VmaAllocation& allocation) {
	if (!MemoryPoolsWanted()) {
		return vk::Result::eErrorFeatureNotPresent;
	}
	vk::Image native;
	auto      result = device.createImage(&info, nullptr, &native);
	if (result != vk::Result::eSuccess) {
		return result;
	}
	vk::MemoryDedicatedRequirements        dedicated {};
	vk::MemoryRequirements2                requirements {.pNext = &dedicated};
	const vk::ImageMemoryRequirementsInfo2 query {.image = native};
	device.getImageMemoryRequirements2(&query, &requirements);
	const auto written = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eDepthStencilAttachment;
	result = PlaceOnCard(requirements, info.usage & written ? MemoryClass::Targets : MemoryClass::Textures, VK_NULL_HANDLE,
	                     native, allocation);
	if (result != vk::Result::eSuccess) {
		device.destroyImage(native, nullptr);
		return result;
	}
	image = native;
	return result;
}

vk::Result GraphicContext::FindMemoryPool(uint32_t type, MemoryClass memory_class, VmaPool& pool) {
	const auto&     rule = PlacementRules[static_cast<size_t>(memory_class)];
	std::lock_guard lock(m_memory_pools_mutex);
	auto&           entry = m_memory_pools[{type, memory_class}];
	if (entry == nullptr) {
		VmaPoolCreateInfo info {};
		info.memoryTypeIndex = type;
		info.blockSize       = rule.block;
		info.priority        = rule.priority;
		const auto result    = static_cast<vk::Result>(vmaCreatePool(allocator, &info, &entry));
		if (result != vk::Result::eSuccess) {
			return result;
		}
	}
	pool = entry;
	return vk::Result::eSuccess;
}

bool GraphicContext::SparseTexturesWanted() const {
	static const bool wanted = [] {
		const char* value = std::getenv("KYTY_SPARSE_TEXTURES");
		return value == nullptr || value[0] != '0';
	}();
	return wanted && sparse_images_enabled && sparse_queue && MemoryPoolsWanted();
}

vk::Result GraphicContext::BindImageLevels(VulkanImage& image, uint32_t first_level, uint32_t end_level, bool tail,
                                           VmaAllocation& allocation) {
	constexpr uint64_t Tile = 64ull * 1024;
	const auto         needed = device.getImageMemoryRequirements(image.image);
	uint32_t           count  = 1;
	vk::SparseImageMemoryRequirements sparse {};
	device.getImageSparseMemoryRequirements(image.image, &count, &sparse);
	const auto granularity = sparse.formatProperties.imageGranularity;
	if (count != 1 || granularity.width == 0 || granularity.height == 0 || needed.alignment != Tile) {
		return vk::Result::eErrorFeatureNotPresent;
	}
	std::vector<vk::SparseImageMemoryBind> levels;
	uint64_t                               size = 0;
	for (uint32_t level = first_level; level < std::min(end_level, sparse.imageMipTailFirstLod); level++) {
		vk::SparseImageMemoryBind bind {};
		bind.subresource  = {vk::ImageAspectFlagBits::eColor, level, 0};
		bind.extent       = vk::Extent3D {std::max(image.extent.width >> level, 1u), std::max(image.extent.height >> level, 1u), 1u};
		bind.memoryOffset = size;
		size += Tile * ((bind.extent.width + granularity.width - 1) / granularity.width) *
		        ((bind.extent.height + granularity.height - 1) / granularity.height);
		levels.push_back(bind);
	}
	vk::SparseMemoryBind tail_bind {};
	if (tail && sparse.imageMipTailSize != 0) {
		tail_bind.resourceOffset = sparse.imageMipTailOffset;
		tail_bind.size           = sparse.imageMipTailSize;
		tail_bind.memoryOffset   = size;
		size += sparse.imageMipTailSize;
	}
	if (size == 0) {
		return vk::Result::eErrorFeatureNotPresent;
	}

	const auto&             rule = PlacementRules[static_cast<size_t>(MemoryClass::Textures)];
	VmaAllocationCreateInfo create {};
	create.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	create.priority      = rule.priority;
	uint32_t type        = 0;
	auto     result = static_cast<vk::Result>(vmaFindMemoryTypeIndex(allocator, needed.memoryTypeBits, &create, &type));
	if (result != vk::Result::eSuccess) {
		return result;
	}
	create.memoryTypeBits = 1u << type;
	if (size >= rule.own_from) {
		create.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	} else if (result = FindMemoryPool(type, MemoryClass::Textures, create.pool); result != vk::Result::eSuccess) {
		return result;
	}
	const VkMemoryRequirements memory {.size = size, .alignment = Tile, .memoryTypeBits = 1u << type};
	VmaAllocationInfo          placed {};
	result = static_cast<vk::Result>(vmaAllocateMemory(allocator, &memory, &create, &allocation, &placed));
	if (result != vk::Result::eSuccess) {
		allocation = nullptr;
		return result;
	}
	for (auto& bind: levels) {
		bind.memory = placed.deviceMemory;
		bind.memoryOffset += placed.offset;
	}
	tail_bind.memory = placed.deviceMemory;
	tail_bind.memoryOffset += placed.offset;
	const vk::SparseImageMemoryBindInfo       level_info {.image = image.image, .bindCount = static_cast<uint32_t>(levels.size()), .pBinds = levels.data()};
	const vk::SparseImageOpaqueMemoryBindInfo tail_info {.image = image.image, .bindCount = 1, .pBinds = &tail_bind};
	const vk::BindSparseInfo info {.imageOpaqueBindCount = tail_bind.size != 0 ? 1u : 0u,
	                               .pImageOpaqueBinds    = &tail_info,
	                               .imageBindCount       = levels.empty() ? 0u : 1u,
	                               .pImageBinds          = &level_info};
	vk::Fence                fence;
	const vk::FenceCreateInfo fence_info {};
	result = device.createFence(&fence_info, nullptr, &fence);
	if (result == vk::Result::eSuccess) {
		{
			std::lock_guard lock(sparse_queue_mutex);
			result = sparse_queue.bindSparse(1, &info, fence);
		}
		if (result == vk::Result::eSuccess) {
			result = device.waitForFences(1, &fence, VK_TRUE, UINT64_MAX);
		}
		device.destroyFence(fence, nullptr);
	}
	if (result != vk::Result::eSuccess) {
		EXIT("Texture memory: vkQueueBindSparse failed: %s\n", vk::to_string(result).c_str());
	}
	return result;
}

bool GraphicContext::CreateSparseImage(const vk::ImageCreateInfo& image_info, uint32_t absent_levels, VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);
	auto create = image_info;
	create.flags |= vk::ImageCreateFlagBits::eSparseBinding | vk::ImageCreateFlagBits::eSparseResidency;
	vk::ImageFormatProperties properties {};
	if (GetImageFormatProperties(create.format, create.imageType, create.tiling, create.usage, create.flags, &properties) !=
	        vk::Result::eSuccess ||
	    create.extent.width > properties.maxExtent.width || create.extent.height > properties.maxExtent.height ||
	    create.mipLevels > properties.maxMipLevels) {
		return false;
	}
	vk::Image native;
	if (device.createImage(&create, nullptr, &native) != vk::Result::eSuccess) {
		return false;
	}
	uint32_t                          count = 1;
	vk::SparseImageMemoryRequirements sparse {};
	device.getImageSparseMemoryRequirements(native, &count, &sparse);
	const auto full     = device.getImageMemoryRequirements(native).size;
	image.image         = native;
	image.extent        = create.extent;
	absent_levels       = std::min(absent_levels, sparse.imageMipTailFirstLod);
	const auto result   = absent_levels == 0 ? vk::Result::eErrorFeatureNotPresent
	                                         : BindImageLevels(image, absent_levels, create.mipLevels, true, image.allocation);
	if (result != vk::Result::eSuccess) {
		device.destroyImage(native, nullptr);
		image.image      = nullptr;
		image.allocation = nullptr;
		return false;
	}
	image.format        = create.format;
	image.image_type    = create.imageType;
	image.layers        = create.arrayLayers;
	image.mip_levels    = create.mipLevels;
	image.samples       = static_cast<uint32_t>(create.samples);
	image.usage         = create.usage;
	image.recyclable    = false;
	image.flags         = create.flags;
	image.absent_levels = absent_levels;
	image.state         = {.layout = create.initialLayout};
	image.subresource_states.clear();

	VmaAllocationInfo placed {};
	vmaGetAllocationInfo(allocator, image.allocation, &placed);
	const auto spared = g_sparse_spared.fetch_add(full - std::min<uint64_t>(full, placed.size)) + full - std::min<uint64_t>(full, placed.size);
	const auto made   = g_sparse_made.fetch_add(1) + 1;
	if (made % 64 == 1) {
		Log::WriteToConsoleAndLog(fmt::format("[kyty-sparse] {} textures made without memory for levels the game has not loaded, "
		                                      "{} MiB not reserved; {} got the levels later\n",
		                                      made, spared / MiB, g_sparse_added.load()));
	}
	return true;
}

void GraphicContext::AddImageLevels(VulkanImage& image, uint32_t first_level) {
	KYTY_PROFILER_FUNCTION();
	if (first_level >= image.absent_levels) {
		return;
	}
	VmaAllocation allocation = nullptr;
	const auto    result     = BindImageLevels(image, first_level, image.absent_levels, false, allocation);
	if (result != vk::Result::eSuccess) {
		LogMemoryBudget();
		EXIT("Texture memory: no memory for levels %u to %u: %s\n", first_level, image.absent_levels, vk::to_string(result).c_str());
	}
	image.added_levels.push_back(allocation);
	image.absent_levels = first_level;
	g_sparse_added.fetch_add(1);
}

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);

	VmaAllocationCreateInfo alloc_info {};
	alloc_info.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
	alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

	vk::Image::CType native_image = VK_NULL_HANDLE;
	if (Recyclable(image_info)) {
		std::lock_guard lock(g_recycled_mutex);
		const auto      found =
		    std::find_if(g_recycled.begin(), g_recycled.end(), [&](const auto& entry) {
			    return SameCreateInfo(entry.create, image_info);
		    });
		if (found != g_recycled.end()) {
			native_image     = found->image;
			image.allocation = found->allocation;
			g_recycled_bytes -= found->size;
			g_recycled.erase(found);
		}
	}
	if (native_image == VK_NULL_HANDLE) {
		auto result = CreateDeviceImage(image_info, native_image, image.allocation);
		if (result != vk::Result::eSuccess) {
			result = static_cast<vk::Result>(vmaCreateImage(
			    allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info), &alloc_info,
			    &native_image, &image.allocation, nullptr));
		}
		if (result != vk::Result::eSuccess) {
			DestroyRecycledImages(allocator);
			result = static_cast<vk::Result>(vmaCreateImage(
			    allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
			    &alloc_info, &native_image, &image.allocation, nullptr));
		}
		if (result != vk::Result::eSuccess) {
			image.image = native_image;
			LogMemoryBudget();
			return false;
		}
	}
	image.image = native_image;

	image.format     = image_info.format;
	image.image_type = image_info.imageType;
	image.extent     = image_info.extent;
	image.layers     = image_info.arrayLayers;
	image.mip_levels = image_info.mipLevels;
	image.samples    = static_cast<uint32_t>(image_info.samples);
	image.usage      = image_info.usage;
	image.recyclable = Recyclable(image_info);
	image.flags      = image_info.flags;
	image.state      = {.layout = image_info.initialLayout};
	image.subresource_states.clear();

	return true;
}

void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);

	vk::ImageCreateInfo create {};
	create.flags         = image.flags;
	create.imageType     = image.image_type;
	create.format        = image.format;
	create.extent        = image.extent;
	create.mipLevels     = image.mip_levels;
	create.arrayLayers   = image.layers;
	create.samples       = static_cast<vk::SampleCountFlagBits>(image.samples);
	create.tiling        = vk::ImageTiling::eOptimal;
	create.usage         = image.usage;
	create.sharingMode   = vk::SharingMode::eExclusive;
	create.initialLayout = vk::ImageLayout::eUndefined;
	if (image.recyclable) {
		VmaAllocationInfo allocation_info {};
		vmaGetAllocationInfo(allocator, image.allocation, &allocation_info);
		std::lock_guard lock(g_recycled_mutex);
		g_recycled.push_back({create, image.image, image.allocation, allocation_info.size});
		g_recycled_bytes += allocation_info.size;
		while (g_recycled.size() > RecycledImagesMax || g_recycled_bytes > RecycledImageBytesMax) {
			const auto& oldest = g_recycled.front();
			Graveyard().Push(allocator, oldest.image, oldest.allocation);
			g_recycled_bytes -= oldest.size;
			g_recycled.erase(g_recycled.begin());
		}
	} else {
		Graveyard().Push(allocator, image.image, image.allocation, std::move(image.added_levels));
	}
	image.added_levels.clear();
	image.absent_levels = 0;
	image.image      = nullptr;
	image.allocation = nullptr;
}

void GraphicContext::TrimRecycledImages() {
	if (allocator == nullptr) {
		return;
	}
	DestroyRecycledImages(allocator);
}

size_t GraphicContext::RecycledImageCount() const {
	std::lock_guard lock(g_recycled_mutex);
	return g_recycled.size();
}

}
