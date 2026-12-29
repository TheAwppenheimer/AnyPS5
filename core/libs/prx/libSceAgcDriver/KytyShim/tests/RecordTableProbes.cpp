#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

// A table of 56 byte records with two buffer descriptors each, as Ghost of Yotei's ray tracing programs read it. The bytes
// between the descriptors of a record must neither refuse the program nor become buffers of it.
namespace {

using namespace Libs::Graphics;
using namespace Libs::Graphics::ShaderRecompiler;

constexpr uint64_t TableBase    = 0x5045000000;
constexpr uint32_t RecordBytes  = 56;
constexpr uint32_t Records      = 5120;
constexpr uint32_t FirstRecord  = 3648;
constexpr uint32_t ProbeStep    = 8;

constexpr std::array<std::array<uint32_t, 14>, 4> Recorded {{
    {0x96bf0c00, 0x00040050, 0x00001081, 0x0001d22c, 0x96d80000, 0x00020050, 0x00006000, 0x0000b004, 0, 0x3f800000, 0x3f001000, 0x3f336667, 0x3f01f000, 0x3f396667},
    {0x3b527a00, 0x00080080, 0x00000040, 0x0001722c, 0x3b572300, 0x00020080, 0x000000de, 0x0000b204, 0, 0x3f800000, 0x3f021000, 0x3f336667, 0x3f03f000, 0x3f396667},
    {0x894b02a8, 0x00080091, 0x0000000f, 0x0001722c, 0x894b014c, 0x00020091, 0x00000036, 0x0000b204, 0, 0x3f800000, 0x3f041000, 0x3f336667, 0x3f05f000, 0x3f396667},
    {0x65bdb738, 0x00040090, 0x00000069, 0x0001722c, 0x65bdaed4, 0x00020090, 0x000000ea, 0x0000b204, 0, 0x3f800000, 0x3f061000, 0x3f336667, 0x3f07f000, 0x3f396667},
}};

void Require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "kyty_shim_record_table_probes: FAILED: %s\n", message);
    std::exit(1);
}

bool Read(void* userdata, uint64_t address, std::span<uint32_t> words) {
    const auto& table = *static_cast<const std::vector<uint32_t>*>(userdata);
    if (address < TableBase || (address & 3u) != 0) return false;
    const auto first = (address - TableBase) / 4;
    if (first + words.size() > table.size()) return false;
    std::copy_n(table.begin() + static_cast<std::ptrdiff_t>(first), words.size(), words.begin());
    return true;
}

IR::DescriptorSource Immediate(std::span<const uint32_t> words) {
    IR::DescriptorSource source;
    source.dword_count = static_cast<uint32_t>(words.size());
    for (size_t i = 0; i < words.size(); ++i) source.dwords[i] = IR::Value(words[i]);
    return source;
}

IR::ResourcePlan Plan(uint32_t offset) {
    IR::ResourcePlan plan;
    plan.stage                      = Libs::Graphics::ShaderType::Compute;
    plan.resource_tracking_complete = true;
    plan.srt_plan_complete          = true;
    const std::array<uint32_t, 4> table {0x45000000, 0x00380050, 0x00001400, 0x00005204};
    IR::DescriptorSource indirect;
    indirect.dword_count         = 4;
    indirect.indirect_descriptor = IR::DescriptorSource::IndirectDescriptor {.table_source = 0, .table_offset = offset, .table_stride = RecordBytes, .indexed = true};
    plan.descriptor_sources.push_back(Immediate(table));
    plan.descriptor_sources.push_back(std::move(indirect));
    IR::BufferResource buffer;
    buffer.source    = 1;
    buffer.formatted = true;
    buffer.read      = true;
    plan.info.buffers.push_back(buffer);
    plan.buffer_vector_access = {true};  // as in the game: the record sizes are read at run time
    IR::CompileSrtWalker(plan);
    return plan;
}

}

int main() {
    const auto* setting = std::getenv("KYTY_PROBE_WHOLE_RECORDS");
    const bool  on      = setting == nullptr || setting[0] != '0';
    std::vector<uint32_t> table(Records * RecordBytes / 4);
    for (size_t i = 0; i < Recorded.size(); ++i)
        std::ranges::copy(Recorded[i], table.begin() + static_cast<std::ptrdiff_t>((FirstRecord + i) * RecordBytes / 4));
    IR::SrtRuntime runtime {};
    runtime.userdata                   = &table;
    runtime.read_specialization_memory = &Read;
    for (const uint32_t offset: {0u, 16u}) {
        const auto                 plan = Plan(offset);
        IR::ResourceSnapshot       snapshot;
        IR::ResourceSpecialization specialization;
        const bool ok = IR::MaterializeResources(plan, runtime, snapshot, specialization);
        if (!on) {
            Require(!ok, "the recorded table was accepted with the fix off: the test does not show the fault");
            continue;
        }
        Require(ok, "the recorded table was refused");
        const auto& root = specialization.buffers.at(0);
        Require(root.indirect_root == 0, "the table was not mapped");
        const auto mapping = root.indirect_mapping_offset;
        uint32_t   found   = 0;
        for (uint32_t probe = 0; mapping + 1 + probe < snapshot.flattened_srt.size() && probe < snapshot.flattened_srt[mapping]; ++probe) {
            const auto ordinal = snapshot.flattened_srt[mapping + 1 + probe];
            if (ordinal == 0) continue;
            const auto at = probe * ProbeStep;
            Require(at % RecordBytes == offset, "bytes between two descriptors became a buffer");
            const auto& value = snapshot.buffers.at(ordinal);
            Require(at / RecordBytes >= FirstRecord && at / RecordBytes < FirstRecord + Recorded.size() &&
                        std::equal(value.dwords.begin(), value.dwords.begin() + 4, table.begin() + static_cast<std::ptrdiff_t>(at / 4)),
                    "a record was mapped to a wrong buffer");
            ++found;
        }
        Require(found == Recorded.size(), "not every record was mapped");
    }
    // The same buffers in other places of the table: the versions of the program must not depend on the order.
    if (on) {
        const auto* group   = std::getenv("KYTY_GROUP_TABLE_BUFFERS");
        const bool  grouped = group == nullptr || group[0] != '0';
        const auto  plan    = Plan(0);
        IR::ResourceSpecialization first;
        bool                       same = true;
        for (size_t shift = 0; shift < Recorded.size(); ++shift) {
            std::ranges::fill(table, 0u);
            for (size_t i = 0; i < Recorded.size(); ++i)
                std::ranges::copy(Recorded[(i + shift) % Recorded.size()], table.begin() + static_cast<std::ptrdiff_t>((FirstRecord + i) * RecordBytes / 4));
            IR::ResourceSnapshot       snapshot;
            IR::ResourceSpecialization specialization;
            Require(IR::MaterializeResources(plan, runtime, snapshot, specialization), "a table in another order was refused");
            const auto mapping = specialization.buffers.at(0).indirect_mapping_offset;
            for (size_t i = 0; i < Recorded.size(); ++i) {
                const auto at      = (FirstRecord + i) * RecordBytes / 4;
                const auto ordinal = snapshot.flattened_srt.at(mapping + 1 + at * 4 / ProbeStep);
                Require(ordinal != 0 && std::equal(table.begin() + static_cast<std::ptrdiff_t>(at), table.begin() + static_cast<std::ptrdiff_t>(at + 4),
                                                   snapshot.buffers.at(ordinal).dwords.begin()), "a record of a reordered table was mapped to a wrong buffer");
            }
            if (shift == 0) first = specialization;
            else same = same && specialization == first;
        }
        Require(same == grouped, grouped ? "the order of the table changed the version" : "the order does not matter with the fix off: the test does not show the fault");
    }
    std::printf("kyty_shim_record_table_probes: ok (%s)\n", on ? "on" : "off");
    return 0;
}
