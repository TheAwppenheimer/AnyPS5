#include "GuestStoreDecode.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace {

namespace Decode = KytyShim::GuestStoreDecode;

constexpr std::size_t PageSize = 4096;

void Require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "kyty_shim_guest_store_decode: FAILED: %s\n", message);
    std::exit(1);
}

struct Case {
    std::vector<std::uint8_t> code;
    std::uint32_t             size;
    int                       base;
    int                       index;
    std::uint32_t             scale;
    std::int64_t              disp;
    int                       reg;
};

void CheckKnown() {
    // the first five are the stores the game waits on
    const Case cases[] = {
        {{0xc7, 0x04, 0x08, 0, 0, 0, 0}, 4, 0, 1, 0, 0, 0},
        {{0xc5, 0xfc, 0x11, 0x52, 0x40}, 32, 2, -1, 0, 0x40, 2},
        {{0xc4, 0xc1, 0x78, 0x11, 0x44, 0x31, 0x10}, 16, 9, 6, 0, 0x10, 0},
        {{0x46, 0x89, 0x2c, 0x3a}, 4, 2, 15, 0, 0, 13},
        {{0xc4, 0xc1, 0x78, 0x11, 0x86, 0xf8, 0x2e, 0, 0}, 16, 14, -1, 0, 0x2ef8, 0},
        {{0x49, 0x89, 0x44, 0xd4, 0x08}, 8, 12, 2, 3, 8, 0},
        {{0x48, 0xc7, 0x03, 0xff, 0xff, 0xff, 0xff}, 8, 3, -1, 0, 0, 0},
        {{0xc5, 0x7a, 0x11, 0x48, 0x04}, 4, 0, -1, 0, 4, 9},
        {{0xc5, 0xfb, 0x11, 0x08}, 8, 0, -1, 0, 0, 1},
        {{0xc5, 0xf9, 0xd6, 0x08}, 8, 0, -1, 0, 0, 1},
        {{0xc5, 0xf9, 0x7e, 0x08}, 4, 0, -1, 0, 0, 1},
        {{0xc4, 0xe1, 0xf9, 0x7e, 0x08}, 8, 0, -1, 0, 0, 1},
        {{0xc5, 0xfd, 0x7f, 0x08}, 32, 0, -1, 0, 0, 1},
        {{0xc5, 0xf8, 0x29, 0x08}, 16, 0, -1, 0, 0, 1},
        {{0x0f, 0x11, 0x08}, 16, 0, -1, 0, 0, 1},
        {{0xf3, 0x0f, 0x11, 0x08}, 4, 0, -1, 0, 0, 1},
        {{0xf2, 0x44, 0x0f, 0x11, 0x08}, 8, 0, -1, 0, 0, 9},
        {{0x66, 0x0f, 0x7f, 0x08}, 16, 0, -1, 0, 0, 1},
        {{0x89, 0x0c, 0x25, 0x10, 0, 0, 0}, 4, -1, -1, 0, 0x10, 1},
    };
    for (const auto& test : cases) {
        std::array<std::uint8_t, 32> code {};
        std::memcpy(code.data(), test.code.data(), test.code.size());
        Decode::Instruction out;
        Require(Decode::Decode(code.data(), out), "a plain store was not decoded");
        Require(out.length == test.code.size(), "a store has the wrong length");
        Require(out.size == test.size && out.base == test.base && out.index == test.index && out.scale == test.scale &&
                    out.disp == test.disp && out.reg == test.reg,
                "a store was decoded wrongly");
    }
}

void CheckRefused() {
    const std::vector<std::uint8_t> cases[] = {
        {0xf0, 0x89, 0x08},             // lock prefix
        {0x01, 0x08},                   // add
        {0x87, 0x08},                   // xchg
        {0x66, 0x89, 0x08},             // word
        {0x88, 0x08},                   // byte
        {0x64, 0x89, 0x08},             // fs
        {0x67, 0x89, 0x08},             // 32-bit address
        {0x89, 0xc8},                   // register to register
        {0x89, 0x05, 0, 0, 0, 0},       // rip relative
        {0xc7, 0x48, 0x08, 0, 0, 0, 0}, // C7 /1
        {0x8b, 0x08},                   // load
        {0xf3, 0xa4},                   // rep movsb
        {0xc5, 0xf8, 0x10, 0x08},       // vector load
        {0xc5, 0xfa, 0x7e, 0x08},       // vmovq load
        {0xc4, 0xe2, 0x79, 0x2e, 0x08}, // vmaskmovps
        {0xf3, 0x0f, 0xd6, 0xc8},       // movq2dq
        {0x0f, 0xb1, 0x08},             // cmpxchg
        {0x0f, 0xc1, 0x08},             // xadd
        {0x62, 0xf1, 0x7c, 0x48, 0x11, 0x08},
    };
    for (const auto& test : cases) {
        std::array<std::uint8_t, 32> code {};
        std::memcpy(code.data(), test.data(), test.size());
        Decode::Instruction out;
        Require(!Decode::Decode(code.data(), out), "an instruction that is no plain store was decoded");
    }
}

#ifdef _WIN32
std::uint8_t* g_guest   = nullptr;
std::uint8_t* g_backing = nullptr;
int           g_faults  = 0;
int           g_stores  = 0;

LONG CALLBACK OnFault(EXCEPTION_POINTERS* exception) {
    const auto& record = *exception->ExceptionRecord;
    if (record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.ExceptionInformation[0] != 1) return EXCEPTION_CONTINUE_SEARCH;
    const auto address = static_cast<std::uint64_t>(record.ExceptionInformation[1]);
    const auto guest   = reinterpret_cast<std::uint64_t>(g_guest);
    if (address < guest || address >= guest + PageSize) return EXCEPTION_CONTINUE_SEARCH;
    std::array<Decode::Store, 8> stores;
    std::size_t                  length = 0;
    const auto                   count  = Decode::Collect(*exception->ContextRecord, address, stores, length);
    if (count == 0) return EXCEPTION_CONTINUE_SEARCH;
    for (std::size_t i = 0; i < count; i++) {
        std::memcpy(g_backing + (stores[i].vaddr - guest), stores[i].data.data(), stores[i].size);
    }
    g_faults++;
    g_stores += static_cast<int>(count);
    Decode::Skip(*exception->ContextRecord, length);
    return EXCEPTION_CONTINUE_EXECUTION;
}

__attribute__((noinline, target("avx"))) void StoreAll(std::uint8_t* target, const float* values) {
    const std::uint64_t index = 16;
    asm volatile(
        "vmovups (%[v]), %%ymm3\n vmovups 32(%[v]), %%ymm12\n movq 8(%[v]), %%r13\n"
        "vmovups %%ymm3, 0x40(%[t])\n vmovups %%ymm12, 0x20(%[t],%[i])\n"
        "movl %%r13d, 0x100(%[t],%[i],4)\n"
        "movq %%r13, 0x180(%[t])\n movl $0x12345678, 0x188(%[t])\n movq $-2, 0x190(%[t])\n"
        "xorl %%eax, %%eax\n"
        "vmovups %%xmm12, 0x200(%[t])\n vmovss %%xmm3, 0x210(%[t])\n vmovsd %%xmm12, 0x218(%[t])\n"
        "vmovaps %%xmm3, 0x220(%[t])\n vmovdqu %%ymm12, 0x240(%[t])\n vmovq %%xmm3, 0x268(%[t])\n vmovd %%xmm12, 0x270(%[t])\n"
        "vzeroupper\n vmovups (%[v]), %%xmm5\n vmovups %%ymm5, 0x2a0(%[t])\n vzeroupper\n"
        : : [t] "r"(target), [v] "r"(values), [i] "r"(index)
        : "rax", "r13", "ymm3", "ymm5", "ymm12", "memory", "cc");
}

void CheckExecuted() {
    const HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, PageSize, nullptr);
    Require(section != nullptr, "could not create the memory");
    g_guest   = static_cast<std::uint8_t*>(MapViewOfFile(section, FILE_MAP_READ, 0, 0, PageSize));
    g_backing = static_cast<std::uint8_t*>(MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PageSize));
    Require(g_guest != nullptr && g_backing != nullptr, "could not map the memory");
    void* handler = AddVectoredExceptionHandler(1, &OnFault);
    alignas(32) std::array<float, 16> values;
    for (std::size_t i = 0; i < values.size(); i++) values[i] = 1.5f + static_cast<float>(i) * 3.25f;
    alignas(PageSize) static std::array<std::uint8_t, PageSize> expected {};
    StoreAll(expected.data(), values.data());
    StoreAll(g_guest, values.data());
    RemoveVectoredExceptionHandler(handler);
    Require(std::memcmp(expected.data(), g_guest, PageSize) == 0, "skipped stores left other bytes than the instructions");
    Require(g_stores == 15 || g_stores == 14, "the stores were not all served");
    Require(g_faults < g_stores / 2, "stores in a row were not taken together");
}
#endif

}

int main() {
    CheckKnown();
    CheckRefused();
#ifdef _WIN32
    CheckExecuted();
    std::printf("%d stores in %d faults\n", g_stores, g_faults);
#endif
    std::puts("kyty_shim_guest_store_decode: ok");
    return 0;
}
