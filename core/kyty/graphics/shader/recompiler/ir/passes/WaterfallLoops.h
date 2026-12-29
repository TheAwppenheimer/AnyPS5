#pragma once

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {

struct WaterfallReport {
	uint32_t                                      found     = 0;
	uint32_t                                      flattened = 0;
	std::vector<std::pair<uint32_t, const char*>> refusals;
};

// A waterfall loop serves one value of a register per round: it reads the value of the first lane that is
// left, runs its body for all lanes with this value, and repeats until no lane is left. Shaders use it because
// a scalar instruction can only take one address for the whole wave. A lane that runs its own copy of the
// program needs no rounds: it runs the body once with its own value, all lanes at the same time.
class WaterfallLoops {
public:
	struct Loop;

	WaterfallLoops();
	~WaterfallLoops();
	WaterfallLoops(WaterfallLoops&&) noexcept;
	WaterfallLoops& operator=(WaterfallLoops&&) noexcept;

	// Looks for the loops whose rounds can be replaced. Changes nothing.
	static WaterfallLoops Find(Program& program);

	// Replaces their rounds. Only right where every invocation runs one lane.
	void Flatten(Program& program);

	[[nodiscard]] uint32_t               Accepted() const { return static_cast<uint32_t>(m_loops.size()); }
	[[nodiscard]] const WaterfallReport& Report() const { return m_report; }

private:
	WaterfallReport                    m_report;
	std::vector<std::unique_ptr<Loop>> m_loops;
};

}
