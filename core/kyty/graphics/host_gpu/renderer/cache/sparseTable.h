#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SPARSETABLE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SPARSETABLE_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <vector>

VK_DEFINE_HANDLE(VmaAllocation)

namespace Libs::Graphics {

class Buffer;
struct GraphicContext;

// Card memory for a buffer that covers all guest addresses but holds something for few of them, like the page table of the buffer cache
// (768 MiB, of which a game uses some 10 MiB). Parts without memory read as zero, new memory is cleared before it is put in place, so the
// GPU can read the buffer at any time.
class SparseTable {
public:
	// False where the GPU cannot do this, or with KYTY_SPARSE_PAGE_TABLE=0: then the buffer needs memory for all of it.
	[[nodiscard]] static bool Supported(const GraphicContext& graphics);
	// The size such a buffer needs to hold this many bytes.
	[[nodiscard]] static uint64_t BufferSize(uint64_t bytes);

	SparseTable(GraphicContext& graphics, const Buffer& buffer);
	~SparseTable();
	KYTY_CLASS_NO_COPY(SparseTable);

	// Makes sure that this part has memory. Commands submitted after the call can write to it.
	void Require(uint64_t offset, uint64_t size);

	[[nodiscard]] uint64_t MemoryBytes() const noexcept { return m_chunks.size() * ChunkBytes; }

private:
	static constexpr uint64_t BlockBytes = 64ull * 1024;
	static constexpr uint64_t ChunkBytes = 4ull * 1024 * 1024;

	struct Chunk {
		VmaAllocation    allocation = nullptr;
		vk::Buffer       buffer; // the same memory as a plain buffer, to clear it
		vk::DeviceMemory memory;
		uint64_t         offset = 0;
	};

	void AddChunk();
	void WaitForFence();

	GraphicContext&      m_graphics;
	vk::Buffer           m_buffer;
	std::vector<Chunk>   m_chunks;
	std::vector<bool>    m_has_memory; // per block of the buffer
	uint64_t             m_used = ChunkBytes; // bytes of the last chunk in use
	vk::CommandPool      m_pool;
	vk::Fence            m_fence;
};

}

#endif
