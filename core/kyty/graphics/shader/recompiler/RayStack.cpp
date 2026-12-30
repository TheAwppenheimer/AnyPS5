#include "graphics/shader/recompiler/RayStack.h"

#include <cstdlib>

namespace Libs::Graphics::ShaderRecompiler {

namespace {

// Stack pointer: the address in shared memory in the low half, the level in the high half, counted in bytes from a negative start to zero.
constexpr uint32_t LevelStep = 4u << 16u;

bool IsPush(std::span<const uint32_t> code, size_t at) {
	return at + 2 < code.size() && (code[at] & 0xffffff00u) == 0xcc024000u && (code[at + 1] & 0xffff01ffu) == 0x180200ffu &&
	       (code[at + 2] & 0xffff0000u) == LevelStep;
}

bool IsPop(std::span<const uint32_t> code, size_t at) {
	return at + 2 < code.size() && (code[at] & 0xffffff00u) == 0xcc034000u && (code[at + 1] & 0xffffff00u) == 0x1801ff00u &&
	       (code[at + 2] & 0xffff0000u) == LevelStep;
}

// The start is loaded twice for every traversal, to begin with and to know an empty stack: S_MOV_B32 with a literal and S_MOVK_I32.
bool IsStart(std::span<const uint32_t> code, size_t at) {
	return at + 1 < code.size() && (code[at] & 0xff80ffffu) == 0xbe8003ffu && (code[at + 1] & 0xffffff03u) == 0xff00u;
}

bool IsShortStart(uint32_t word, uint32_t start) {
	return (word & 0xff800000u) == 0xb0000000u && (word & 0xffffu) == start;
}

}

std::optional<RayStack> FindRayStack(std::span<const uint32_t> code) {
	uint32_t pushes = 0;
	uint32_t pops   = 0;
	uint32_t starts = 0;
	uint32_t step   = 0;
	uint32_t start  = 0;
	for (size_t at = 0; at < code.size(); at++) {
		const bool push = IsPush(code, at);
		if (push || IsPop(code, at)) {
			if (step != 0 && step != code[at + 2]) {
				return std::nullopt;
			}
			step = code[at + 2];
			(push ? pushes : pops)++;
		} else if (IsStart(code, at)) {
			if (start != 0 && start != code[at + 1]) {
				return std::nullopt;
			}
			start = code[at + 1];
			starts++;
		}
	}
	// A box node has four children: three go on the stack.
	if (pops == 0 || pushes != pops * 3u || starts != pops || (step & 0xffffu) == 0) {
		return std::nullopt;
	}
	uint32_t short_starts = 0;
	for (const auto word: code) {
		short_starts += IsShortStart(word, start) ? 1u : 0u;
	}
	if (short_starts != starts) {
		return std::nullopt;
	}
	return RayStack {.level_bytes = step & 0xffffu, .levels = (0x10000u - start) / 4u};
}

uint32_t ShortenedSharedDwords(const RayStack& stack, uint32_t dwords, uint32_t limit_bytes) {
	static const bool wanted = [] {
		const char* value = std::getenv("KYTY_SHORT_RAY_STACKS");
		return value == nullptr || value[0] != '0';
	}();
	constexpr uint32_t MinLevels = 8;
	const uint32_t     all       = stack.level_bytes * stack.levels;
	const uint32_t     bytes     = dwords * 4u;
	if (!wanted || dwords % 128u != 0 || all > bytes || bytes - all >= limit_bytes) {
		return 0;
	}
	const uint32_t rest   = bytes - all;
	const uint32_t levels = (limit_bytes - rest) / stack.level_bytes;
	const uint32_t size   = (rest + levels * stack.level_bytes + 511u) / 512u * 128u + levels;
	return levels < MinLevels || levels >= stack.levels || levels >= 128u || size * 4u > limit_bytes ? 0u : size;
}

std::vector<uint32_t> ShortenRayStack(std::span<const uint32_t> code, const RayStack& stack, uint32_t levels) {
	const uint32_t        before = 0x10000u - stack.levels * 4u;
	const uint32_t        after  = 0x10000u - levels * 4u;
	std::vector<uint32_t> result(code.begin(), code.end());
	for (size_t at = 0; at < code.size(); at++) {
		if (IsStart(code, at)) {
			result[at + 1] = after;
		} else if (IsShortStart(code[at], before)) {
			result[at] = (code[at] & 0xffff0000u) | after;
		}
	}
	return result;
}

}
