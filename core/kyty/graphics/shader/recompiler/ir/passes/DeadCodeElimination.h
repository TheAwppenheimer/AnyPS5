#pragma once

#include "graphics/shader/recompiler/ir/Block.h"

namespace Libs::Graphics::ShaderRecompiler::IR {

struct Program;

void RemoveIdentities(Program& program);
void EliminateDeadCode(const BlockList& blocks);
uint32_t EliminateMaskedSelects(const BlockList& blocks);

// Whether a lane's result only depends on the operands of this lane
bool ComputesPerLane(ValueOpcode op);

}
