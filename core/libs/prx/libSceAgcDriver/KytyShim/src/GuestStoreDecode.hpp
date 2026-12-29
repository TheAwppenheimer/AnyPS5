#pragma once

#include "FaultReplay.hpp"
#include "kernel/guestStore.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

// Decodes the plain stores of the game: they write whole dwords from a register or an immediate, read no memory and change no flags.
namespace KytyShim::GuestStoreDecode {

using Store = Libs::LibKernel::Memory::GuestStore;

enum class Source { Register, Immediate, Vector };

struct Instruction {
    std::size_t   length = 0;
    int           base   = -1;
    int           index  = -1;
    std::uint32_t scale  = 0;
    std::int64_t  disp   = 0;
    Source        source = Source::Register;
    int           reg    = 0;
    std::uint64_t value  = 0;
    std::uint32_t size   = 0;
};

inline std::uint32_t VectorStoreSize(std::uint8_t op, std::uint32_t prefix, bool wide, bool full) {
    const std::uint32_t whole = full ? 32 : 16;
    switch (op) {
        case 0x11: return prefix == 2 ? 4u : prefix == 3 ? 8u : whole;
        case 0x29: return prefix <= 1 ? whole : 0u;
        case 0x7F: return prefix == 1 || prefix == 2 ? whole : 0u;
        case 0xD6: return prefix == 1 && !full ? 8u : 0u;
        case 0x7E: return prefix == 1 && !full ? (wide ? 8u : 4u) : 0u;
        default: return 0;
    }
}

inline bool Decode(const std::uint8_t* code, Instruction& out) {
    std::size_t   i      = 0;
    std::uint32_t prefix = 0;
    for (; i < 4; i++) {
        const auto b = code[i];
        if (b == 0x66) {
            if (prefix == 0) prefix = 1;
        } else if (b == 0xF3) {
            prefix = 2;
        } else if (b == 0xF2) {
            prefix = 3;
        } else {
            break;
        }
    }
    bool rex_r = false;
    bool rex_x = false;
    bool rex_b = false;
    bool wide  = false;
    if ((code[i] & 0xF0u) == 0x40u) {
        wide  = (code[i] & 8u) != 0;
        rex_r = (code[i] & 4u) != 0;
        rex_x = (code[i] & 2u) != 0;
        rex_b = (code[i] & 1u) != 0;
        i++;
    }
    out          = {};
    const auto b = code[i];
    bool immediate = false;
    if (b == 0x89 || b == 0xC7) {
        if (prefix != 0) return false;
        out.size   = wide ? 8 : 4;
        immediate  = b == 0xC7;
        out.source = immediate ? Source::Immediate : Source::Register;
        i++;
    } else if (b == 0x0F) {
        const auto op = code[i + 1];
        out.size      = VectorStoreSize(op, prefix, wide, false);
        out.source    = Source::Vector;
        i += 2;
    } else if (b == 0xC5 || b == 0xC4) {
        if (i != 0) return false;
        std::uint8_t last = code[1];
        rex_r             = (code[1] & 0x80u) == 0;
        i                 = 2;
        if (b == 0xC4) {
            if ((code[1] & 0x1Fu) != 1) return false;
            rex_x = (code[1] & 0x40u) == 0;
            rex_b = (code[1] & 0x20u) == 0;
            last  = code[2];
            wide  = (last & 0x80u) != 0;
            i     = 3;
        }
        const auto op   = code[i++];
        const auto pp   = last & 3u;
        const bool scalar = op == 0x11 && pp >= 2;
        if (!scalar && ((last >> 3u) & 0xFu) != 0xFu) return false;
        out.size   = VectorStoreSize(op, pp, wide, (last & 4u) != 0);
        out.source = Source::Vector;
    } else {
        return false;
    }
    if (out.size == 0) return false;
    const auto byte = code[i++];
    const auto mod  = byte >> 6u;
    const auto rm   = byte & 7u;
    const auto reg  = (byte >> 3u) & 7u;
    if (mod == 3 || (immediate && reg != 0)) return false;
    out.reg = static_cast<int>(reg | (rex_r ? 8u : 0u));
    bool disp32 = mod == 2;
    if (rm == 4) {
        const auto sib   = code[i++];
        const int  index = static_cast<int>(((sib >> 3u) & 7u) | (rex_x ? 8u : 0u));
        out.scale        = sib >> 6u;
        out.index        = index == 4 ? -1 : index;
        if ((sib & 7u) == 5 && mod == 0) {
            disp32 = true;
        } else {
            out.base = static_cast<int>((sib & 7u) | (rex_b ? 8u : 0u));
        }
    } else if (rm == 5 && mod == 0) {
        return false;
    } else {
        out.base = static_cast<int>(rm | (rex_b ? 8u : 0u));
    }
    if (mod == 1) {
        out.disp = static_cast<std::int8_t>(code[i++]);
    } else if (disp32) {
        std::int32_t disp = 0;
        std::memcpy(&disp, code + i, sizeof(disp));
        out.disp = disp;
        i += sizeof(disp);
    }
    if (immediate) {
        std::int32_t value = 0;
        std::memcpy(&value, code + i, sizeof(value));
        out.value = static_cast<std::uint64_t>(static_cast<std::int64_t>(value));
        i += sizeof(value);
    }
    out.length = i;
    return true;
}

inline bool ReadVector(FaultReplay::Context& context, int reg, std::uint32_t size, void* data) {
#ifdef _WIN32
    if ((context.ContextFlags & CONTEXT_FLOATING_POINT) != CONTEXT_FLOATING_POINT) return false;
    std::memcpy(data, &context.FltSave.XmmRegisters[reg], size < 16 ? size : 16);
    if (size <= 16) return true;
    if ((context.ContextFlags & CONTEXT_XSTATE) != CONTEXT_XSTATE) return false;
    DWORD64 mask = 0;
    if (!GetXStateFeaturesMask(&context, &mask)) return false;
    auto* upper = static_cast<std::uint8_t*>(data) + 16;
    if ((mask & XSTATE_MASK_AVX) == 0) {
        std::memset(upper, 0, 16);
        return true;
    }
    DWORD length = 0;
    auto* high   = static_cast<const std::uint8_t*>(LocateXStateFeature(&context, XSTATE_AVX, &length));
    if (high == nullptr || length < 256) return false;
    std::memcpy(upper, high + static_cast<std::size_t>(reg) * 16, 16);
    return true;
#else
    if (size > 16 || context.uc_mcontext.fpregs == nullptr) return false;
    std::memcpy(data, &context.uc_mcontext.fpregs->_xmm[reg], size);
    return true;
#endif
}

inline std::uint64_t Address(FaultReplay::Context& context, const Instruction& instruction) {
    const auto value = [&](int reg) { return *FaultReplay::Register(context, reg); };
    return (instruction.base >= 0 ? value(instruction.base) : 0) +
           (instruction.index >= 0 ? value(instruction.index) << instruction.scale : 0) + static_cast<std::uint64_t>(instruction.disp);
}

inline bool Read(FaultReplay::Context& context, const Instruction& instruction, Store& store) {
    store.vaddr = Address(context, instruction);
    store.size  = instruction.size;
    if (instruction.source == Source::Vector) return ReadVector(context, instruction.reg, instruction.size, store.data.data());
    const auto value = instruction.source == Source::Immediate ? instruction.value : *FaultReplay::Register(context, instruction.reg);
    std::memcpy(store.data.data(), &value, instruction.size);
    return true;
}

// Collects the faulted store and the stores right after it on the same page. Returns their count and the code bytes they take.
template <std::size_t Capacity>
std::size_t Collect(FaultReplay::Context& context, std::uint64_t address, std::array<Store, Capacity>& stores, std::size_t& length) {
    constexpr std::uint64_t PageMask = ~std::uint64_t {0xFFF};
    const auto*             code     = reinterpret_cast<const std::uint8_t*>(FaultReplay::InstructionPointer(context));
    std::size_t             count    = 0;
    length                           = 0;
    while (count < Capacity) {
        // an instruction takes at most 15 bytes: never read the next code page, which may not be mapped
        const auto at = reinterpret_cast<std::uint64_t>(code + length);
        if (count != 0 && ((at ^ (at + 15)) & PageMask) != 0) break;
        Instruction instruction;
        if (!Decode(code + length, instruction)) break;
        auto&      store = stores[count];
        const auto ea    = Address(context, instruction);
        if ((ea & 3u) != 0 || ((ea ^ address) & PageMask) != 0 || ((ea ^ (ea + instruction.size - 1)) & PageMask) != 0) break;
        if (count == 0 && (address < ea || address - ea >= instruction.size)) break;
        if (!Read(context, instruction, store)) break;
        length += instruction.length;
        count++;
    }
    return count;
}

inline void Skip(FaultReplay::Context& context, std::size_t length) {
#ifdef _WIN32
    context.Rip += length;
#else
    context.uc_mcontext.gregs[REG_RIP] += static_cast<greg_t>(length);
#endif
}

}
