#include "prx/libSceAgcDriver/Execution/include/FrameCapture.hpp"

#include <array>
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
#include <vector>

namespace {

constexpr std::uint64_t GuestBase = 0x200c00000;
constexpr std::uint64_t Block = 0x10000;
constexpr std::uint64_t ShaderHeader = GuestBase + 0x100;
constexpr std::uint64_t ShaderCode = GuestBase + 0x800;
constexpr std::uint64_t Commands = GuestBase + 0x7000;
constexpr std::uint64_t Output = GuestBase + Block;
constexpr std::uint64_t Display = GuestBase + 2 * Block;
constexpr std::uint64_t GuestBytes = 3 * Block;
constexpr std::uint32_t Threads = 64;
constexpr std::uint32_t Groups = 8;
constexpr std::uint32_t Dispatches = 8;
constexpr std::uint64_t SlotBytes = Threads * Groups * sizeof(std::uint32_t);
constexpr std::uint64_t DumpBytes = Dispatches * SlotBytes;
constexpr std::uint32_t Fill = 0xdeadbeefu;
constexpr std::uint32_t SharedMemoryBlocks = 128;
constexpr std::uint32_t Format32UInt = 20;
constexpr std::uint32_t Wave64Dispatch = 0x41;

// 64 KiB of shared memory, more than some devices have: every thread writes its own value (tag of the dispatch, group,
// thread) and reads the one of its neighbour, 400 times; stores the number of wrong values.
constexpr std::array<std::uint32_t, 34> SharedMemoryCode{
    0x34020082u,              // v_lshlrev_b32 v1, 2, v0
    0x8f098808u,              // s_lshl_b32 s9, s8, 8
    0x80090009u,              // s_add_u32 s9, s9, s0
    0x4a040009u,              // v_add_nc_u32 v2, s9, v0
    0x3a0c0081u,              // v_xor_b32 v6, 1, v0
    0x340e0c82u,              // v_lshlrev_b32 v7, 2, v6
    0x4a100c09u,              // v_add_nc_u32 v8, s9, v6
    0x7e080280u,              // v_mov_b32 v4, 0
    0xb00a0190u,              // s_movk_i32 s10, 400
    0xd834e000u, 0x00000201u, // ds_write_b32 v1, v2 offset:0xe000
    0xbf8c0000u,              // s_waitcnt 0
    0xbf8a0000u,              // s_barrier
    0xd8d8e000u, 0x03000007u, // ds_read_b32 v3, v7 offset:0xe000
    0xbf8c0000u,              // s_waitcnt 0
    0x7d8a1103u,              // v_cmp_ne_u32 vcc, v3, v8
    0x50080880u,              // v_add_co_ci_u32 v4, vcc, 0, v4, vcc
    0xbf8a0000u,              // s_barrier
    0x808a810au,              // s_sub_u32 s10, s10, 1
    0xbf07800au,              // s_cmp_lg_u32 s10, 0
    0xbf85fff3u,              // s_cbranch_scc1 -13
    0x8f0b8608u,              // s_lshl_b32 s11, s8, 6
    0x4a0a000bu,              // v_add_nc_u32 v5, s11, v0
    0x340a0a82u,              // v_lshlrev_b32 v5, 2, v5
    0xe0701000u, 0x80010405u, // buffer_store_dword v4, v5, s[4:7], 0 offen
    0xbf810000u,              // s_endpgm
    0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u, 0xbf9f0000u,
};

void append(std::vector<std::uint32_t>& words, std::uint32_t opcode, std::initializer_list<std::uint32_t> payload) {
    words.push_back(0xc0000000u | (static_cast<std::uint32_t>(payload.size() - 1) << 16u) | (opcode << 8u));
    words.insert(words.end(), payload);
}

std::vector<std::uint32_t> dispatchWords() {
    std::vector<std::uint32_t> words;
    append(words, 0x76, {0x20c, static_cast<std::uint32_t>(ShaderCode >> 8u), static_cast<std::uint32_t>(ShaderCode >> 40u)});
    append(words, 0x76, {0x212, 0u});
    append(words, 0x76, {0x213, (8u << 1u) | (1u << 7u) | (SharedMemoryBlocks << 15u)});
    append(words, 0x76, {0x207, Threads, 1u, 1u});
    for (std::uint32_t dispatch = 0; dispatch < Dispatches; ++dispatch) {
        const auto target = Output + dispatch * SlotBytes;
        append(words, 0x76, {0x240, (dispatch + 1u) << 24u, 0u, 0u, 0u, static_cast<std::uint32_t>(target),
                             static_cast<std::uint32_t>((target >> 32u) & 0xffffu), static_cast<std::uint32_t>(SlotBytes),
                             (0x01016facu & ~(0x7fu << 12u)) | (Format32UInt << 12u) | (3u << 28u)});
        append(words, 0x15, {Groups, 1u, 1u, Wave64Dispatch});
    }
    return words;
}

void write(std::span<std::byte> memory, std::uint64_t address, const void* data, std::size_t bytes) {
    const auto offset = address - GuestBase;
    if (offset > memory.size() || bytes > memory.size() - offset) throw std::runtime_error("fixture memory write past the guest mapping");
    std::memcpy(memory.data() + offset, data, bytes);
}

void makeCapture(const std::filesystem::path& path) {
    using AgcDriver::FrameCallKind;
    auto memory = std::vector<std::byte>(GuestBytes);
    struct Header {
        Shader shader{};
        ShaderUserData user{};
    };
    Header header{};
    header.shader.file_header = 0x34333231;
    header.shader.version = 0x18;
    header.shader.header_size = sizeof(Header);
    header.shader.shader_size = static_cast<std::uint32_t>(sizeof(SharedMemoryCode));
    header.shader.code = reinterpret_cast<const void*>(ShaderCode);
    header.shader.type = 0;
    header.shader.user_data = reinterpret_cast<ShaderUserData*>(ShaderHeader + offsetof(Header, user));
    write(memory, ShaderHeader, &header, sizeof(header));
    write(memory, ShaderCode, SharedMemoryCode.data(), sizeof(SharedMemoryCode));
    const auto words = dispatchWords();
    write(memory, Commands, words.data(), words.size() * sizeof(std::uint32_t));
    const std::vector<std::uint32_t> fill(Block / sizeof(std::uint32_t), Fill);
    write(memory, Output, fill.data(), Block);

    AgcDriver::FrameCaptureWriter writer(path);
    writer.WriteRange(GuestBase, memory.size(), AgcDriver::FrameRangeKind::Watched, 0, 7);
    const auto snapshot = writer.WriteSnapshot(GuestBase, memory);
    std::uint64_t ordinal = 0;
    std::uint64_t windowCalls = 0;
    const auto emit = [&](AgcDriver::FrameCall call) {
        call.ordinal = ++ordinal;
        call.timeNs = ordinal * 1000u;
        call.thread = 1;
        writer.WriteCall(call);
    };
    const auto windowed = [&](AgcDriver::FrameCall call) {
        emit(std::move(call));
        ++windowCalls;
    };
    const auto submit = [&] {
        windowed({.kind = FrameCallKind::Submit, .address = Commands, .size = words.size()});
    };
    const auto flip = [&] { windowed({.kind = FrameCallKind::Flip, .accepted = 1, .cpuFlip = true, .values = {7, UINT64_MAX, 1, 0}}); };
    emit({.kind = FrameCallKind::RegisterShader, .address = ShaderHeader});
    emit({.kind = FrameCallKind::RegisterVideoOutput, .values = {7}});
    emit({.kind = FrameCallKind::DisplayBuffer, .address = Display, .values = {0, 0x8000000022000000ull, 64, 4, 0, 0, 0, 0, 0}});
    emit({.kind = FrameCallKind::FrameStart, .values = {1}});
    submit();
    flip();
    windowed({.kind = FrameCallKind::FrameStart, .values = {2}});
    submit();
    flip();
    emit({.kind = FrameCallKind::End, .accepted = 2});
    writer.Finish("{\"magic\":\"aps5-frame-capture 1\",\"arena_base\":65536,\"arena_bytes\":1082331693056,"
                  "\"start_boundary\":1,\"frames\":2,\"calls\":" + std::to_string(windowCalls) + ",\"prologue_calls\":3,\"ranges\":1,"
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

}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: kyty_shim_shared_memory_dispatches_tests <agc_frame_replay>");
        const std::filesystem::path tool = argv[1];
        const auto root = std::filesystem::temp_directory_path() /
                          ("kyty-shared-memory-dispatches-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(root);
        makeCapture(root / "capture");
        char address[32];
        std::snprintf(address, sizeof(address), "0x%llx", static_cast<unsigned long long>(Output));
        const auto log = root / "replay.log";
        const auto dump = root / "output.bin";
        const auto command = quote(tool) + " " + quote(root / "capture") + " --strict --no-synthesize --repeat 1 --cold-pipelines --frames " +
                             quote(root / "frames") + " --dump " + address + ":" + std::to_string(DumpBytes) + ":" + quote(dump) + " > " +
                             quote(log) + " 2>&1";
        std::fflush(nullptr);
#ifdef _WIN32
        const int status = std::system(('"' + command + '"').c_str());
#else
        const int status = std::system(command.c_str());
#endif
        const auto raw = readFile(dump);
        if (status != 0 || raw.size() != DumpBytes) {
            const bool vulkanRequired = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
            std::cerr << "replay did not complete" << (vulkanRequired ? "" : "; skipping (no usable Vulkan device?)") << '\n';
            const auto text = readFile(log);
            std::cerr << text.substr(text.size() > 4000 ? text.size() - 4000 : 0) << '\n';
            return vulkanRequired ? 1 : 77;
        }
        std::vector<std::uint32_t> output(raw.size() / sizeof(std::uint32_t));
        std::memcpy(output.data(), raw.data(), output.size() * sizeof(std::uint32_t));
        int failures = 0;
        for (std::uint32_t dispatch = 0; dispatch < Dispatches; ++dispatch) {
            std::uint64_t wrong = 0;
            bool          ran   = true;
            for (std::uint32_t thread = 0; thread < Threads * Groups; ++thread) {
                const auto value = output[dispatch * Threads * Groups + thread];
                ran &= value <= 400u;
                wrong += value;
            }
            std::cout << "dispatch " << dispatch << ": " << (ran ? std::to_string(wrong) + " wrong values" : "did not run") << '\n';
            failures += !ran || wrong != 0;
        }
        if (failures != 0) return 1;
        std::filesystem::remove_all(root);
        std::cout << "kyty_shim_shared_memory_dispatches: ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
