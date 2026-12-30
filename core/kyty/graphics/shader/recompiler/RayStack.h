#ifndef EMULATOR_SRC_GRAPHICS_SHADER_RECOMPILER_RAYSTACK_H_
#define EMULATOR_SRC_GRAPHICS_SHADER_RECOMPILER_RAYSTACK_H_

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler {

// The traversal stack ray tracing compute shaders keep at the end of their shared memory: levels of one dword per thread. The shader goes on
// in scratch memory when these levels are full, so it also works with fewer of them.
struct RayStack {
	uint32_t level_bytes = 0;
	uint32_t levels      = 0;
};

// Nothing for a shader without such a stack.
[[nodiscard]] std::optional<RayStack> FindRayStack(std::span<const uint32_t> code);

// The size of the shared memory with as many levels as fit in the limit, 0 if that does not help or with KYTY_SHORT_RAY_STACKS=0. The
// console has blocks of 128 dwords; the number of levels is in the rest, which is how KeptRayStackLevels knows it.
[[nodiscard]] uint32_t ShortenedSharedDwords(const RayStack& stack, uint32_t dwords, uint32_t limit_bytes);
[[nodiscard]] constexpr uint32_t KeptRayStackLevels(uint32_t shared_dwords) noexcept { return shared_dwords % 128u; }

[[nodiscard]] std::vector<uint32_t> ShortenRayStack(std::span<const uint32_t> code, const RayStack& stack, uint32_t levels);

}

#endif
