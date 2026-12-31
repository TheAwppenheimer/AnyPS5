#include "graphics/host_gpu/renderer/cache/sparseTable.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <vk_mem_alloc.h>

namespace Libs::Graphics {

bool SparseTable::Supported(const GraphicContext& graphics) {
	static const bool wanted = [] {
		const char* value = std::getenv("KYTY_SPARSE_PAGE_TABLE");
		return value == nullptr || value[0] != '0';
	}();
	return wanted && graphics.sparse_queue;
}

uint64_t SparseTable::BufferSize(uint64_t bytes) {
	return Common::AlignUp(bytes, BlockBytes);
}

SparseTable::SparseTable(GraphicContext& graphics, const Buffer& buffer)
    : m_graphics(graphics), m_buffer(buffer.Handle()), m_has_memory(buffer.Size() / BlockBytes) {
	EXIT_IF(buffer.Size() % BlockBytes != 0);
	const auto needed = graphics.device.getBufferMemoryRequirements(m_buffer);
	if (BlockBytes % needed.alignment != 0) {
		EXIT("SparseTable: the GPU places memory in blocks of %" PRIu64 " bytes\n", static_cast<uint64_t>(needed.alignment));
	}
	vk::CommandPoolCreateInfo pool {};
	pool.flags            = vk::CommandPoolCreateFlagBits::eTransient;
	pool.queueFamilyIndex = graphics.readback_family;
	EXIT_IF(graphics.device.createCommandPool(&pool, nullptr, &m_pool) != vk::Result::eSuccess);
	const vk::FenceCreateInfo fence {};
	EXIT_IF(graphics.device.createFence(&fence, nullptr, &m_fence) != vk::Result::eSuccess);
}

SparseTable::~SparseTable() {
	for (const auto& chunk: m_chunks) {
		m_graphics.device.destroyBuffer(chunk.buffer, nullptr);
		vmaFreeMemory(m_graphics.allocator, chunk.allocation);
	}
	m_graphics.device.destroyCommandPool(m_pool, nullptr);
	m_graphics.device.destroyFence(m_fence, nullptr);
}

void SparseTable::WaitForFence() {
	const auto result = m_graphics.device.waitForFences(1, &m_fence, VK_TRUE, UINT64_MAX);
	if (result != vk::Result::eSuccess) {
		EXIT("SparseTable: waiting for the GPU failed: %s\n", vk::to_string(result).c_str());
	}
	EXIT_IF(m_graphics.device.resetFences(1, &m_fence) != vk::Result::eSuccess);
}

void SparseTable::AddChunk() {
	auto&                device = m_graphics.device;
	Chunk                chunk;
	vk::BufferCreateInfo plain {};
	plain.size  = ChunkBytes;
	plain.usage = vk::BufferUsageFlagBits::eTransferDst;
	EXIT_IF(device.createBuffer(&plain, nullptr, &chunk.buffer) != vk::Result::eSuccess);

	const auto           table = device.getBufferMemoryRequirements(m_buffer);
	const auto           own   = device.getBufferMemoryRequirements(chunk.buffer);
	VkMemoryRequirements needed {};
	needed.size           = std::max<uint64_t>(own.size, ChunkBytes);
	needed.alignment      = std::max<uint64_t>(own.alignment, BlockBytes);
	needed.memoryTypeBits = own.memoryTypeBits & table.memoryTypeBits;
	VmaAllocationCreateInfo create {};
	create.flags         = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	create.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	create.priority      = 1.0f;
	VmaAllocationInfo placed {};
	const auto result = static_cast<vk::Result>(vmaAllocateMemory(m_graphics.allocator, &needed, &create, &chunk.allocation, &placed));
	if (result != vk::Result::eSuccess) {
		m_graphics.LogMemoryBudget();
		EXIT("SparseTable: no card memory for the page table: %s\n", vk::to_string(result).c_str());
	}
	chunk.memory = placed.deviceMemory;
	chunk.offset = placed.offset;
	EXIT_IF(static_cast<vk::Result>(vmaBindBufferMemory(m_graphics.allocator, chunk.allocation, chunk.buffer)) !=
	        vk::Result::eSuccess);

	EXIT_IF(device.resetCommandPool(m_pool, vk::CommandPoolResetFlagBits::eReleaseResources) != vk::Result::eSuccess);
	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = m_pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = 1;
	vk::CommandBuffer command;
	EXIT_IF(device.allocateCommandBuffers(&allocate, &command) != vk::Result::eSuccess);
	const vk::CommandBufferBeginInfo begin {.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
	EXIT_IF(command.begin(&begin) != vk::Result::eSuccess);
	command.fillBuffer(chunk.buffer, 0, ChunkBytes, 0);
	EXIT_IF(command.end() != vk::Result::eSuccess);
	const vk::SubmitInfo submit {.commandBufferCount = 1, .pCommandBuffers = &command};
	{
		std::lock_guard lock(m_graphics.sparse_queue_mutex);
		EXIT_IF(m_graphics.sparse_queue.submit(1, &submit, m_fence) != vk::Result::eSuccess);
	}
	WaitForFence();
	m_chunks.push_back(chunk);
	m_used = 0;
}

void SparseTable::Require(uint64_t offset, uint64_t size) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(size == 0 || offset / BlockBytes >= m_has_memory.size() || (offset + size - 1) / BlockBytes >= m_has_memory.size());
	const auto last  = (offset + size - 1) / BlockBytes;
	bool       bound = false;
	for (auto block = offset / BlockBytes; block <= last; block++) {
		if (m_has_memory[block]) {
			continue;
		}
		if (m_used == ChunkBytes) {
			AddChunk();
		}
		const auto&                  chunk = m_chunks.back();
		const vk::SparseMemoryBind   bind {.resourceOffset = block * BlockBytes,
		                                   .size           = BlockBytes,
		                                   .memory         = chunk.memory,
		                                   .memoryOffset   = chunk.offset + m_used};
		const vk::SparseBufferMemoryBindInfo buffer {.buffer = m_buffer, .bindCount = 1, .pBinds = &bind};
		const vk::BindSparseInfo             info {.bufferBindCount = 1, .pBufferBinds = &buffer};
		vk::Result                           result;
		{
			std::lock_guard lock(m_graphics.sparse_queue_mutex);
			result = m_graphics.sparse_queue.bindSparse(1, &info, m_fence);
		}
		if (result != vk::Result::eSuccess) {
			EXIT("SparseTable: vkQueueBindSparse failed: %s\n", vk::to_string(result).c_str());
		}
		WaitForFence();
		m_used += BlockBytes;
		m_has_memory[block] = true;
		bound               = true;
	}
	if (bound) {
		LOGF("Page table: %" PRIu64 " KiB of card memory in use\n",
		     (m_chunks.size() * ChunkBytes - (ChunkBytes - m_used)) / 1024u);
	}
}

}
