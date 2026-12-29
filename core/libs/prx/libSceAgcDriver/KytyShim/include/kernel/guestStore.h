#pragma once

#include <array>
#include <cstdint>

namespace Libs::LibKernel::Memory {

struct GuestStore {
	uint64_t                vaddr = 0;
	uint32_t                size  = 0;
	std::array<uint32_t, 8> data {};
};

}
