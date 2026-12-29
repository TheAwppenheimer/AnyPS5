#include "prx/libSceAgcDriver/Execution/include/FrameCapture.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr std::uint64_t GuestBase = 0x200800000;
constexpr std::uint64_t Block = 0x10000;
constexpr std::uint64_t VertexHeader = GuestBase + 0x100;
constexpr std::uint64_t PixelHeader = GuestBase + 0x300;
constexpr std::uint64_t ComputeHeader = GuestBase + 0x500;
constexpr std::uint64_t VertexCode = GuestBase + 0x800;
constexpr std::uint64_t PixelCode = GuestBase + 0x900;
constexpr std::uint64_t ComputeCode = GuestBase + 0xa00;
constexpr std::uint64_t Commands = GuestBase + 0x1000;
constexpr std::uint64_t Depth = GuestBase + Block;
constexpr std::uint64_t Stencil = GuestBase + 5 * Block;
constexpr std::uint64_t Color = GuestBase + 6 * Block;
constexpr std::uint64_t PrimerColor = GuestBase + 10 * Block;
constexpr std::uint64_t SecondStencil = GuestBase + 14 * Block;
constexpr std::uint64_t Htile = GuestBase + 15 * Block;
constexpr std::uint64_t ExtraPlanes = GuestBase + 16 * Block;
constexpr std::uint32_t ManyPlanes = 8;
constexpr std::uint64_t GuestBytes = 24 * Block;
constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Height = 4;
constexpr std::uint32_t RetiledWidth = 256;
constexpr std::uint32_t RetiledHeight = 208;
constexpr std::uint32_t RetiledWriteX = 48;
constexpr std::uint32_t EndProgram = 0xbf810000;
constexpr std::uint32_t StencilValue = 0x5a;
constexpr std::uint32_t SecondStencilValue = 0x11;
constexpr std::uint32_t HtileBytes = 0x8000;
constexpr std::uint32_t HtileBit = 0x20000000u;
constexpr std::string_view Notice = "view that would replace the bound depth target bound as null image";
constexpr std::string_view Abort = "depth target requires rediscovery before final acquisition";

constexpr std::array<std::uint32_t, 16> VertexWords{
    0x7e000d05, 0x080200f4, 0x10020300, 0x100202f4, 0x060202f3, 0x060400f3, 0x10040500, 0x060404f3,
    0x7e060280, 0x7e0802f2, 0xf80008cf, 0x04030201, EndProgram, EndProgram, EndProgram, EndProgram,
};

constexpr std::array<std::uint32_t, 7> StencilWriteWords{
    0x7e040300u, 0x7e060301u, 0x7e0802ffu, StencilValue, 0xf0201108u, 0x00020402u, EndProgram,
};

constexpr std::array<std::uint32_t, 6> RetiledStencilWriteWords{
    0x4a0400b0u, 0x7e060301u, 0x7e080280u, 0xf0201108u, 0x00020402u, EndProgram,
};

constexpr std::array<std::uint32_t, 7> DepthWriteWords{
    0x7e040300u, 0x7e060301u, 0x7e0802ffu, std::bit_cast<std::uint32_t>(0.75f), 0xf0201108u, 0x00020402u, EndProgram,
};

enum class Variant {
    Control, Sample, Storage, Mips, Stencil, StencilFilled, StencilEmpty, StencilWrite,
    RetiledSeed, RetiledReference, RetiledWrite,
    PlanesReference, PlanesSwitched, PlanesSecond, PlanesParked, PlanesParkedTwice,
    PlanesDepthReference, PlanesDepth, PlanesSampledReference, PlanesSampled, PlanesSampledParked,
    PlanesClearReference, PlanesClearNone, PlanesClear, PlanesCarried, PlanesMany,
};

struct Case {
    const char* name;
    Variant variant;
    bool notice;
};

constexpr std::array Cases{
    Case{"control", Variant::Control, false},
    Case{"sample", Variant::Sample, false},
    Case{"storage", Variant::Storage, true},
    Case{"mips", Variant::Mips, true},
    Case{"stencil", Variant::Stencil, true},
    Case{"stencil-filled", Variant::StencilFilled, false},
    Case{"stencil-empty", Variant::StencilEmpty, false},
    Case{"stencil-write", Variant::StencilWrite, false},
    Case{"retiled-seed", Variant::RetiledSeed, false},
    Case{"retiled-reference", Variant::RetiledReference, false},
    Case{"retiled-write", Variant::RetiledWrite, false},
    Case{"planes-reference", Variant::PlanesReference, false},
    Case{"planes-switched", Variant::PlanesSwitched, false},
    Case{"planes-second", Variant::PlanesSecond, false},
    Case{"planes-parked", Variant::PlanesParked, false},
    Case{"planes-parked-twice", Variant::PlanesParkedTwice, false},
    Case{"planes-depth-reference", Variant::PlanesDepthReference, false},
    Case{"planes-depth", Variant::PlanesDepth, false},
    Case{"planes-sampled-reference", Variant::PlanesSampledReference, false},
    Case{"planes-sampled", Variant::PlanesSampled, false},
    Case{"planes-sampled-parked", Variant::PlanesSampledParked, false},
    Case{"planes-clear-reference", Variant::PlanesClearReference, false},
    Case{"planes-clear-none", Variant::PlanesClearNone, false},
    Case{"planes-clear", Variant::PlanesClear, false},
    Case{"planes-carried", Variant::PlanesCarried, false},
    Case{"planes-many", Variant::PlanesMany, false},
};

std::uint32_t low(std::uint64_t address) {
    return static_cast<std::uint32_t>(address >> 8u);
}

std::uint32_t high(std::uint64_t address) {
    return static_cast<std::uint32_t>(address >> 40u);
}

std::uint32_t bits(float value) {
    return std::bit_cast<std::uint32_t>(value);
}

void append(std::vector<std::uint32_t>& words, std::uint32_t opcode, std::initializer_list<std::uint32_t> payload) {
    words.push_back(0xc0000000u | (static_cast<std::uint32_t>(payload.size() - 1) << 16u) | (opcode << 8u));
    words.insert(words.end(), payload);
}

bool usesRetiledStencil(Variant variant) {
    return variant == Variant::RetiledSeed || variant == Variant::RetiledReference ||
           variant == Variant::RetiledWrite;
}

bool writesStencil(Variant variant) {
    return variant == Variant::StencilWrite || variant == Variant::RetiledWrite;
}

bool usesPlanes(Variant variant) {
    return variant >= Variant::PlanesReference;
}

bool samplesPlane(Variant variant) {
    return variant == Variant::PlanesSampledReference || variant == Variant::PlanesSampled ||
           variant == Variant::PlanesSampledParked;
}

bool usesHtile(Variant variant) {
    return variant == Variant::PlanesClearReference || variant == Variant::PlanesClearNone ||
           variant == Variant::PlanesClear;
}

bool writesDepth(Variant variant) {
    return variant == Variant::PlanesParked || variant == Variant::PlanesParkedTwice ||
           variant == Variant::PlanesSampledParked || variant == Variant::PlanesMany;
}

std::uint32_t standard4kbOffset(std::uint32_t x, std::uint32_t y) {
    const auto tile = (y / 64u) * (RetiledWidth / 64u) + x / 64u;
    const auto offset = (x & 0xfu) | ((x & 0x10u) << 5u) | ((x & 0x20u) << 6u) |
                        ((y & 0x1fu) << 4u) | ((y & 0x20u) << 5u);
    return tile * 4096u + offset;
}

bool usesStencilTest(Variant variant) {
    return variant == Variant::StencilFilled || variant == Variant::StencilEmpty || writesStencil(variant) ||
           usesRetiledStencil(variant);
}

void appendStencilWrite(std::vector<std::uint32_t>& words, std::uint32_t width,
                        std::uint32_t height, bool retiled) {
    constexpr std::uint32_t Format8UInt = 5;
    append(words, 0x76, {0x20c, low(ComputeCode), high(ComputeCode)});
    append(words, 0x76, {0x212, 0u, (16u << 1u) | (1u << 11u)});
    append(words, 0x76, {0x207, Width, Height, 1u});
    append(words, 0x76,
           {0x248, low(Stencil), high(Stencil) | (Format8UInt << 20u) | (((width - 1u) & 3u) << 30u),
            ((width - 1u) >> 2u) | ((height - 1u) << 14u), retiled ? 0x90500004u : 0x91800004u,
            0u, 0u, 0u, 0u});
    append(words, 0x15, {1u, 1u, 1u, 0x41u});
}

void appendDepthWrite(std::vector<std::uint32_t>& words, std::uint32_t width, std::uint32_t height) {
    constexpr std::uint32_t Format32Float = 22;
    append(words, 0x76, {0x20c, low(ComputeCode), high(ComputeCode)});
    append(words, 0x76, {0x212, 0u, (16u << 1u) | (1u << 11u)});
    append(words, 0x76, {0x207, width, height, 1u});
    append(words, 0x76,
           {0x248, low(Depth), high(Depth) | (Format32Float << 20u) | (((width - 1u) & 3u) << 30u),
            ((width - 1u) >> 2u) | ((height - 1u) << 14u), 0x91800004u, 0u, 0u, 0u, 0u});
    append(words, 0x15, {1u, 1u, 1u, 0x41u});
}

void appendPlaneDraw(std::vector<std::uint32_t>& words, std::uint64_t plane, std::uint64_t color, std::uint32_t control,
                     std::uint32_t operation, std::uint32_t reference) {
    append(words, 0x69, {0x013, low(plane)});
    append(words, 0x69, {0x015, low(plane)});
    append(words, 0x69, {0x01b, high(plane)});
    append(words, 0x69, {0x01d, high(plane)});
    append(words, 0x69, {0x318, low(color)});
    append(words, 0x69, {0x390, high(color)});
    append(words, 0x69, {0x10b, operation});
    append(words, 0x69, {0x10c, reference});
    append(words, 0x69, {0x200, control});
    append(words, 0x2d, {3, 2});
}

void appendPlanes(std::vector<std::uint32_t>& words, Variant variant, std::uint32_t width, std::uint32_t height) {
    constexpr std::uint32_t Always = 0x773u;
    constexpr std::uint32_t AlwaysWritingDepth = 0x777u;
    constexpr std::uint32_t StencilEqual = 0x213u;
    constexpr std::uint32_t StencilAndDepthEqual = 0x223u;
    constexpr std::uint32_t AlwaysBelowDepth = 0x713u;
    constexpr std::uint32_t NoStencil = 0x72u;
    constexpr std::uint32_t Keep = 0u;
    constexpr std::uint32_t Replace = 0x30u;
    const auto fill = [&](std::uint64_t plane, std::uint32_t value, std::uint32_t control) {
        appendPlaneDraw(words, plane, PrimerColor, control, Replace, 0x01ffff00u | value);
    };
    const bool second = variant != Variant::PlanesReference && variant != Variant::PlanesDepthReference &&
                        variant != Variant::PlanesSampledReference;
    const bool depth = variant == Variant::PlanesDepthReference || variant == Variant::PlanesDepth;
    if (variant == Variant::PlanesCarried) {
        const auto htile = [&](bool enabled) {
            append(words, 0x69, {0x010, 3u | (enabled ? HtileBit : 0u)});
            append(words, 0x69, {0x011, 1u | (enabled ? HtileBit : 0u)});
            append(words, 0x69, {0x005, enabled ? low(Htile) : 0u});
            append(words, 0x69, {0x01e, enabled ? high(Htile) : 0u});
        };
        htile(true);
        fill(Stencil, StencilValue, AlwaysWritingDepth);
        fill(SecondStencil, SecondStencilValue, Always);
        htile(false);
        appendPlaneDraw(words, Stencil, Color, StencilAndDepthEqual, Keep, 0xff00u | StencilValue);
        return;
    }
    if (variant == Variant::PlanesMany) {
        fill(Stencil, StencilValue, Always);
        for (std::uint32_t i = 0; i < ManyPlanes; ++i) fill(ExtraPlanes + i * Block, i + 1u, Always);
        for (std::uint32_t i = 0; i < 2u; ++i) {
            appendDepthWrite(words, width, height);
            fill(SecondStencil, SecondStencilValue, Always);
        }
        appendPlaneDraw(words, Stencil, Color, StencilEqual, Keep, 0xff00u | StencilValue);
        return;
    }
    if (usesHtile(variant)) {
        fill(Stencil, StencilValue, AlwaysWritingDepth);
        if (variant != Variant::PlanesClearNone) {
            append(words, 0x50, {0x40300000u, 0u, 0u, static_cast<std::uint32_t>(Htile), static_cast<std::uint32_t>(Htile >> 32u),
                                 HtileBytes});
        }
        appendPlaneDraw(words, variant == Variant::PlanesClearReference ? Stencil : SecondStencil, PrimerColor,
                        AlwaysBelowDepth, variant == Variant::PlanesClearReference ? Keep : Replace,
                        0x01ffff00u | SecondStencilValue);
        appendPlaneDraw(words, Stencil, Color, StencilEqual, Keep, 0xff00u | StencilValue);
        return;
    }
    fill(Stencil, StencilValue, Always);
    if (writesDepth(variant)) appendDepthWrite(words, width, height);
    if (second) fill(SecondStencil, SecondStencilValue, depth ? AlwaysWritingDepth : Always);
    if (variant == Variant::PlanesParkedTwice) {
        appendDepthWrite(words, width, height);
        fill(SecondStencil, SecondStencilValue, Always);
        appendDepthWrite(words, width, height);
    }
    if (variant == Variant::PlanesDepthReference) {
        appendPlaneDraw(words, Stencil, PrimerColor, AlwaysWritingDepth, Keep, 0xff00u);
    }
    if (variant == Variant::PlanesSecond) {
        appendPlaneDraw(words, Stencil, PrimerColor, Always, Keep, 0xff00u);
        appendPlaneDraw(words, SecondStencil, Color, StencilEqual, Keep, 0xff00u | SecondStencilValue);
        return;
    }
    if (samplesPlane(variant)) {
        appendPlaneDraw(words, second ? SecondStencil : Stencil, Color, NoStencil, Keep, 0u);
        return;
    }
    appendPlaneDraw(words, Stencil, Color, depth ? StencilAndDepthEqual : StencilEqual, Keep, 0xff00u | StencilValue);
}

std::array<std::uint32_t, 16> pixelWords(Variant variant) {
    std::array<std::uint32_t, 16> words;
    words.fill(EndProgram);
    if (variant == Variant::Storage) {
        const std::array data{
            0x7e040280u, 0x7e060280u, 0x7e080204u, 0xf0201108u, 0x00020402u,
            0x7e0e02f2u, 0xf800180fu, 0x07070707u, EndProgram,
        };
        std::ranges::copy(data, words.begin());
    } else if (samplesPlane(variant)) {
        const std::array data{
            0x7e040280u, 0x7e060280u, 0xf0001108u, 0x00020402u, 0x7e082304u, 0x100808ffu, 0x3b808081u,
            0xf800180fu, 0x04040404u, EndProgram,
        };
        std::ranges::copy(data, words.begin());
    } else {
        const std::array data{
            0x7e040280u, 0x7e060280u, 0xf0001108u, 0x00020402u, 0xf800180fu, 0x04040404u, EndProgram,
        };
        std::ranges::copy(data, words.begin());
    }
    return words;
}

std::vector<std::uint32_t> drawWords(Variant variant, std::uint32_t width, std::uint32_t height) {
    std::vector<std::uint32_t> words;
    const bool stencil_test = usesStencilTest(variant);
    const bool planes = usesPlanes(variant);
    const bool stencil = variant == Variant::Stencil || stencil_test || planes;
    const std::pair<std::uint32_t, std::uint32_t> context[]{
        {0x2d5, 0x2000},
        {0x1b3, 0x2}, {0x1b4, 0x2}, {0x1b6, 0}, {0x207, 0}, {0x200, 0x72}, {0x203, 0},
        {0x2dc, 0xaa00}, {0x2f8, 0}, {0x293, 0},
        {0x80, 0}, {0x8d, 0}, {0x83, 0xffff},
        {0x2f9, 0x2d}, {0x313, 0x6000}, {0x30e, 0xffffffff}, {0x30f, 0xffffffff},
        {0x206, 0x43f}, {0x204, 0x80000}, {0x205, 0x240},
        {0x8e, 0xf}, {0x8f, 0xf}, {0x202, 0xcc0010},
        {0x1c4, 0}, {0x1c5, 9}, {0x1c3, 4}, {0x31c, 0x28628},
        {0x31b, 0}, {0x31d, 0}, {0x3b0, ((width - 1u) << 14u) | (height - 1u)},
        {0x3b8, 0x906c000}, {0x1e0, 0},
        {0xc, 0}, {0xd, (height << 16u) | width},
        {0x81, 0x80000000}, {0x82, (height << 16u) | width},
        {0x90, 0x80000000}, {0x91, (height << 16u) | width},
        {0x94, 0x80000000}, {0x95, (height << 16u) | width},
        {0x10f, bits(width / 2.0f)}, {0x110, bits(width / 2.0f)},
        {0x111, bits(-(height / 2.0f))}, {0x112, bits(height / 2.0f)},
        {0x113, bits(0.5f)}, {0x114, bits(0.25f)},
        {0xb4, 0}, {0xb5, bits(1.0f)},
        {0x2fe, 0}, {0x302, 0}, {0x306, 0}, {0x30a, 0},
        {0x318, low(Color)}, {0x390, high(Color)}, {0x292, 2},
        {0x000, 0}, {0x002, 0}, {0x007, ((height - 1u) << 16u) | (width - 1u)},
        {0x008, 0}, {0x009, bits(1.0f)}, {0x00a, 0}, {0x00b, usesHtile(variant) ? bits(1.0f) : 0u},
        {0x010, 3u | (usesHtile(variant) ? HtileBit : 0u)},
        {0x011, (stencil ? 1u : 0u) | (usesHtile(variant) ? HtileBit : 0u)},
        {0x005, usesHtile(variant) ? low(Htile) : 0u}, {0x01e, usesHtile(variant) ? high(Htile) : 0u},
        {0x012, low(Depth)}, {0x014, low(Depth)}, {0x01a, high(Depth)}, {0x01c, high(Depth)},
        {0x013, stencil ? low(Stencil) : 0u}, {0x015, stencil ? low(Stencil) : 0u},
        {0x01b, stencil ? high(Stencil) : 0u}, {0x01d, stencil ? high(Stencil) : 0u},
    };
    const std::pair<std::uint32_t, std::uint32_t> shader[]{
        {0xc8, low(VertexCode)}, {0xc9, high(VertexCode)}, {0x8b, 1u << 1u}, {0x8c, 0},
        {0x008, low(PixelCode)}, {0x009, high(PixelCode)}, {0x00a, 0}, {0x00b, 16u << 1u},
    };
    const bool native_read = variant == Variant::Control || stencil_test || planes;
    const std::uint32_t format = samplesPlane(variant) ? 5u : native_read || variant == Variant::Storage ? 22u : 21u;
    const std::uint64_t source = samplesPlane(variant) ? Stencil : Depth;
    const std::uint32_t swizzle = native_read ? 0x924u : 0xfacu;
    const std::uint32_t last_level = variant == Variant::Mips || variant == Variant::Stencil ? 1u : 0u;
    const std::array<std::uint32_t, 8> texture{
        low(source),
        high(source) | (format << 20u) | (((width - 1u) & 3u) << 30u),
        ((width - 1u) >> 2u) | ((height - 1u) << 14u),
        0x91800000u | (last_level << 16u) | swizzle,
        0,
        last_level << 4u,
        0,
        0,
    };
    std::array<std::uint32_t, 16> user{};
    user[4] = bits(0.5f);
    std::ranges::copy(texture, user.begin() + 8);
    append(words, 0x79, {0x242, 4});
    for (const auto& [offset, value] : context) append(words, 0x69, {offset, value});
    for (const auto& [offset, value] : shader) append(words, 0x76, {offset, value});
    for (std::uint32_t i = 0; i < user.size(); ++i) append(words, 0x76, {0x00c + i, user[i]});
    if (planes) {
        appendPlanes(words, variant, width, height);
        return words;
    }
    if (stencil_test) {
        append(words, 0x69, {0x318, low(PrimerColor)});
        append(words, 0x69, {0x390, high(PrimerColor)});
        append(words, 0x69, {0x200, 0x773u});
        append(words, 0x2d, {3, 2});
        if (writesStencil(variant)) appendStencilWrite(words, width, height, usesRetiledStencil(variant));
        append(words, 0x69, {0x318, low(Color)});
        append(words, 0x69, {0x390, high(Color)});
        append(words, 0x69, {0x200, 0x213u});
        append(words, 0x69, {0x10c, 0xff00u | StencilValue});
    }
    append(words, 0x2d, {3, 2});
    return words;
}

template <typename T, std::size_t Extent>
void write(std::span<std::byte> memory, std::uint64_t address, std::span<const T, Extent> items) {
    const auto offset = address - GuestBase;
    if (offset > memory.size() || items.size_bytes() > memory.size() - offset) {
        throw std::runtime_error("fixture memory write past the guest mapping");
    }
    std::memcpy(memory.data() + offset, items.data(), items.size_bytes());
}

void writeShader(std::span<std::byte> memory, std::uint64_t address, std::uint64_t code, std::uint8_t type,
                 std::span<const std::uint32_t> words) {
    struct Header {
        Shader shader{};
        ShaderUserData user{};
        std::array<ShaderRegister, 4> registers{};
    };
    Header header{};
    header.shader.file_header = 0x34333231;
    header.shader.version = 0x18;
    header.shader.header_size = sizeof(Header);
    header.shader.shader_size = static_cast<std::uint32_t>(words.size_bytes());
    header.shader.code = reinterpret_cast<const void*>(code);
    header.shader.type = type;
    header.shader.user_data = reinterpret_cast<ShaderUserData*>(address + offsetof(Header, user));
    if (type == 1) {
        header.registers = {{{0x008, low(code)}, {0x009, high(code)}, {0x00b, 16u << 1u}, {0x00a, 0}}};
        header.shader.sh_registers = reinterpret_cast<ShaderRegister*>(address + offsetof(Header, registers));
        header.shader.num_sh_registers = static_cast<std::uint8_t>(header.registers.size());
    }
    write(memory, address, std::span<const Header>(&header, 1));
    write(memory, code, words);
}

void makeCapture(const std::filesystem::path& path, Variant variant) {
    using AgcDriver::FrameCallKind;
    auto memory = std::vector<std::byte>(GuestBytes);
    const auto pixel = pixelWords(variant);
    const auto width = usesRetiledStencil(variant) ? RetiledWidth : Width;
    const auto height = usesRetiledStencil(variant) ? RetiledHeight : Height;
    const auto commands = drawWords(variant, width, height);
    writeShader(memory, VertexHeader, VertexCode, 2, VertexWords);
    writeShader(memory, PixelHeader, PixelCode, 1, pixel);
    if (writesStencil(variant)) {
        const auto shader = variant == Variant::RetiledWrite ? std::span<const std::uint32_t>(RetiledStencilWriteWords)
                                                            : std::span<const std::uint32_t>(StencilWriteWords);
        writeShader(memory, ComputeHeader, ComputeCode, 0, shader);
    }
    const bool compute = writesStencil(variant) || writesDepth(variant);
    if (writesDepth(variant)) writeShader(memory, ComputeHeader, ComputeCode, 0, DepthWriteWords);
    write(memory, Commands, std::span(commands));
    std::vector<std::uint32_t> depth((Stencil - Depth) / sizeof(std::uint32_t), bits(0.75f));
    write(memory, Depth, std::span<const std::uint32_t>(depth));
    if (usesHtile(variant)) std::fill_n(memory.begin() + (Htile - GuestBase), HtileBytes, std::byte{0xff});
    if (variant == Variant::StencilFilled) {
        std::fill_n(memory.begin() + (Stencil - GuestBase), Block, static_cast<std::byte>(StencilValue));
    }
    if (usesRetiledStencil(variant)) {
        for (std::uint32_t offset = 0; offset < Block; ++offset) {
            memory[Stencil - GuestBase + offset] = (offset / 29u + offset / 239u) % 5u == 0u
                ? std::byte{0} : static_cast<std::byte>(StencilValue);
        }
    }
    if (variant == Variant::RetiledReference) {
        for (std::uint32_t y = 0; y < Height; ++y) {
            for (std::uint32_t x = RetiledWriteX; x < RetiledWriteX + Width; ++x) {
                memory[Stencil - GuestBase + standard4kbOffset(x, y)] = std::byte{0};
            }
        }
    }

    AgcDriver::FrameCaptureWriter writer(path);
    writer.WriteRange(GuestBase, memory.size(), AgcDriver::FrameRangeKind::Watched, 0, 7);
    const auto snapshot = writer.WriteSnapshot(GuestBase, memory);
    std::uint64_t ordinal = 0;
    const auto emit = [&](AgcDriver::FrameCall call) {
        call.ordinal = ++ordinal;
        call.timeNs = ordinal * 1000u;
        call.thread = 1;
        writer.WriteCall(call);
    };
    emit({.kind = FrameCallKind::RegisterShader, .address = VertexHeader});
    emit({.kind = FrameCallKind::RegisterShader, .address = PixelHeader});
    if (compute) emit({.kind = FrameCallKind::RegisterShader, .address = ComputeHeader});
    emit({.kind = FrameCallKind::RegisterVideoOutput, .values = {7}});
    emit({.kind = FrameCallKind::DisplayBuffer, .address = Color,
          .values = {0, 0x8000000022000000ull, width, height, 0, 0, 0, 0, 0}});
    emit({.kind = FrameCallKind::FrameStart, .values = {1}});
    emit({.kind = FrameCallKind::Submit, .address = Commands, .size = commands.size()});
    emit({.kind = FrameCallKind::Flip, .accepted = 1, .cpuFlip = true, .values = {7, UINT64_MAX, 1, 0}});
    emit({.kind = FrameCallKind::End, .accepted = 2});
    writer.Finish("{\"magic\":\"aps5-frame-capture 1\",\"arena_base\":65536,\"arena_bytes\":1082331693056,"
                  "\"start_boundary\":1,\"frames\":1,\"calls\":2,\"prologue_calls\":" +
                  std::to_string(compute ? 5 : 4) + ",\"ranges\":1,"
                  "\"snapshot_bytes\":" + std::to_string(snapshot) +
                  ",\"unreadable_bytes\":0,\"host_only_sample_bytes\":0,\"warnings\":[]}\n");
}

std::string readFile(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

std::string quote(const std::filesystem::path& path) {
    return "\"" + path.string() + "\"";
}

struct Replay {
    bool completed = false;
    std::string log;
    std::string frame;
};

Replay replay(const std::filesystem::path& tool, const std::filesystem::path& root, const Case& test) {
    const auto directory = root / test.name;
    std::filesystem::create_directories(directory);
    makeCapture(directory / "capture", test.variant);
    const auto log = directory / "replay.log";
    const auto frames = directory / "frames";
    const auto command = quote(tool) + " " + quote(directory / "capture") +
                         " --strict --no-synthesize --repeat 1 --cold-pipelines --frames " + quote(frames) + " > " +
                         quote(log) + " 2>&1";
    std::fflush(nullptr);
#ifdef _WIN32
    const int status = std::system(('"' + command + '"').c_str());
#else
    const int status = std::system(command.c_str());
#endif
    Replay result;
    result.log = readFile(log);
    result.frame = readFile(frames / "replay-0.bmp");
    result.completed = status == 0 && !result.frame.empty();
    return result;
}

std::vector<Replay> replayAll(const std::filesystem::path& tool, const std::filesystem::path& root) {
    constexpr std::size_t Workers = 3;
    std::vector<Replay> results(Cases.size());
    results[0] = replay(tool, root, Cases[0]);
    if (!results[0].completed) return results;
    std::atomic<std::size_t> next{1};
    std::vector<std::jthread> workers;
    for (std::size_t worker = 0; worker < Workers; ++worker) {
        workers.emplace_back([&] {
            for (auto i = next++; i < Cases.size(); i = next++) {
                try {
                    results[i] = replay(tool, root, Cases[i]);
                } catch (const std::exception& error) {
                    results[i].log = error.what();
                }
            }
        });
    }
    workers.clear();
    return results;
}

void printTail(const std::string& log) {
    constexpr std::size_t TailBytes = 4000;
    std::cerr << (log.size() > TailBytes ? log.substr(log.size() - TailBytes) : log) << '\n';
}

void printVulkanDiagnostics(std::string_view log) {
    constexpr std::string_view layer = "Insert instance layer \"VK_LAYER_KHRONOS_validation\"";
    while (!log.empty()) {
        const auto end = log.find('\n');
        const auto line = log.substr(0, end);
        if (line.find("VUID-") != std::string_view::npos || line.find(layer) != std::string_view::npos ||
            line.find("was not found but was requested by env var VK_INSTANCE_LAYERS") != std::string_view::npos) {
            std::cout << "  " << line << '\n';
        }
        if (end == std::string_view::npos) break;
        log.remove_prefix(end + 1);
    }
}

}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: kyty_shim_depth_target_alias_tests <agc_frame_replay>");
        const std::filesystem::path tool = argv[1];
        const auto root = std::filesystem::temp_directory_path() /
                          ("kyty-depth-target-alias-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(root);
        const bool vulkan_required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
        std::string control_frame;
        std::string stencil_filled_frame;
        std::string retiled_seed_frame;
        std::string retiled_reference_frame;
        std::string planes_depth_frame;
        std::string planes_sampled_frame;
        std::string planes_clear_frame;
        int failures = 0;
        const auto results = replayAll(tool, root);
        for (std::size_t index = 0; index < Cases.size(); ++index) {
            const auto& test = Cases[index];
            const auto& result = results[index];
            printVulkanDiagnostics(result.log);
            if (test.variant == Variant::Control) {
                if (!result.completed) {
                    std::cerr << "control replay did not complete" << (vulkan_required ? "" : "; skipping (no usable Vulkan device?)")
                              << '\n';
                    printTail(result.log);
                    return vulkan_required ? 1 : 77;
                }
                control_frame = result.frame;
            }
            std::string failure;
            if (!result.completed) {
                failure = result.log.find(Abort) != std::string::npos ? "the bound depth target was retired" : "the replay failed";
            } else if (test.notice != (result.log.find(Notice) != std::string::npos)) {
                failure = test.notice ? "no null-image notice for a view that overlaps the bound depth target"
                                      : "unexpected null-image notice";
            } else if (test.variant == Variant::Sample && result.frame != control_frame) {
                failure = "the raw depth read differs from the native-format control";
            } else if (test.variant == Variant::StencilEmpty && result.frame == stencil_filled_frame) {
                failure = "stencil-test controls did not distinguish the filled and empty planes";
            } else if (test.variant == Variant::StencilWrite && result.frame != stencil_filled_frame) {
                failure = "the compute-written stencil did not match the filled-plane control";
            } else if (test.variant == Variant::RetiledReference && result.frame == retiled_seed_frame) {
                failure = "standard-layout writes did not select visible stencil texels";
            } else if (test.variant == Variant::RetiledWrite && result.frame != retiled_reference_frame) {
                failure = "the retiled storage write did not match the guest-byte reference";
            } else if ((test.variant == Variant::PlanesReference || test.variant == Variant::PlanesSwitched ||
                        test.variant == Variant::PlanesSecond || test.variant == Variant::PlanesParked ||
                        test.variant == Variant::PlanesParkedTwice || test.variant == Variant::PlanesMany) &&
                       result.frame != stencil_filled_frame) {
                failure = "a stencil plane lost its content to the other plane of the same depth buffer";
            } else if (test.variant == Variant::PlanesCarried && result.frame != planes_depth_frame) {
                failure = "a stencil plane did not follow its depth buffer into a new image";
            } else if (test.variant == Variant::PlanesDepth && result.frame != planes_depth_frame) {
                failure = "depth written with the second stencil plane was not seen with the first";
            } else if (test.variant == Variant::PlanesSampledReference && result.frame == stencil_filled_frame) {
                failure = "the sampled plane control does not show the plane";
            } else if ((test.variant == Variant::PlanesSampled || test.variant == Variant::PlanesSampledParked) &&
                       result.frame != planes_sampled_frame) {
                failure = "a shader read the bound stencil plane instead of the one it asked for";
            } else if (test.variant == Variant::PlanesClearNone && result.frame == planes_clear_frame) {
                failure = "the depth clear controls do not show the clear";
            } else if (test.variant == Variant::PlanesClear && result.frame != planes_clear_frame) {
                failure = "a pending depth clear was lost when the stencil plane changed";
            } else if ((usesStencilTest(test.variant) || usesPlanes(test.variant)) && result.log.find("VUID-") != std::string::npos) {
                failure = "stencil replay logged a Vulkan validation error";
            }
            if (test.variant == Variant::StencilFilled) {
                stencil_filled_frame = result.frame;
            } else if (test.variant == Variant::RetiledSeed) {
                retiled_seed_frame = result.frame;
            } else if (test.variant == Variant::RetiledReference) {
                retiled_reference_frame = result.frame;
            } else if (test.variant == Variant::PlanesDepthReference) {
                planes_depth_frame = result.frame;
            } else if (test.variant == Variant::PlanesSampledReference) {
                planes_sampled_frame = result.frame;
            } else if (test.variant == Variant::PlanesClearReference) {
                planes_clear_frame = result.frame;
            }
            if (failure.empty()) {
                std::cout << test.name << ": ok\n";
                if (const auto at = result.log.find(Notice); at != std::string::npos) {
                    const auto newline = result.log.rfind('\n', at);
                    const auto start = newline == std::string::npos ? 0 : newline + 1;
                    const auto end = result.log.find('\n', at);
                    std::cout << "  " << result.log.substr(start, end == std::string::npos ? std::string::npos : end - start)
                              << '\n';
                }
                continue;
            }
            ++failures;
            std::cerr << test.name << ": " << failure << '\n';
            printTail(result.log);
        }
        if (failures != 0) return 1;
        std::filesystem::remove_all(root);
        std::cout << "kyty_shim_depth_target_alias: ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
