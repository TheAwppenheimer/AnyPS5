#include "graphics/shader/recompiler/ir/passes/WaterfallLoops.h"

#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"

#include <algorithm>
#include <compare>
#include <set>
#include <span>
#include <unordered_set>

namespace Libs::Graphics::ShaderRecompiler::IR {

struct WaterfallLoops::Loop {
	Block*                           header = nullptr;
	Block*                           latch  = nullptr;
	Block*                           merge  = nullptr;
	Value                            lanes;
	std::vector<Inst*>               reads;
	std::vector<Inst*>               compares;
	std::vector<Inst*>               masks;
	std::vector<Inst*>               votes;
	std::vector<Block*>              body;
	std::unordered_set<const Inst*>  rounds;
};

namespace {

using Op = ValueOpcode;

Inst* Producer(Value value, Op op) {
	auto* inst = value.Resolve().TryInstruction();
	return inst != nullptr && inst->GetOpcode() == op ? inst : nullptr;
}

bool IsWord(Value value, uint32_t expected) {
	value = value.Resolve();
	return value.IsImmediate() && value.GetType() == Type::U32 && value.U32() == expected;
}

bool IsSelect(Op op) {
	return op == Op::SelectU1 || op == Op::SelectU32 || op == Op::SelectF32 || op == Op::SelectF64;
}

// The other operand of a commutative instruction when one operand passes the test
template <typename Test>
Value OtherOperand(const Inst& inst, Test&& test) {
	for (size_t index = 0; index < 2u; ++index) {
		if (test(inst.Arg(index).Resolve())) return inst.Arg(index ^ 1u).Resolve();
	}
	return {};
}

// One condition of a lane mask: `source` is set for the lane, or is not set
struct Term {
	const Inst* source   = nullptr;
	bool        inverted = false;

	auto operator<=>(const Term&) const = default;
};

// A lane mask as the conditions that all have to hold, sorted
class Terms {
public:
	void Add(Term term) {
		const auto at = std::ranges::lower_bound(m_terms, term);
		if (at == m_terms.end() || *at != term) m_terms.insert(at, term);
	}

	bool AddBit(Value bit) {
		bit = bit.Resolve();
		if (bit.IsImmediate()) return bit.GetType() == Type::U1 && bit.U1();
		const auto* inst = bit.TryInstruction();
		if (inst == nullptr) return false;
		if (inst->GetOpcode() == Op::LogicalAnd) return AddBit(inst->Arg(0)) && AddBit(inst->Arg(1));
		return AddOne(inst, false);
	}

	bool AddWords(Value low, Value high, bool wide) {
		std::vector<Term> words[2];
		if (!Leaves(low, 0, words[0]) || (wide && !Leaves(high, 1, words[1]))) return false;
		for (auto& word: words) {
			std::ranges::sort(word);
			word.erase(std::unique(word.begin(), word.end()), word.end());
		}
		if (wide && words[0] != words[1]) return false;
		for (const auto& [mask, inverted]: words[0]) {
			if (mask->GetOpcode() != Op::Ballot) {
				Add({mask, inverted});
				continue;
			}
			if (!inverted) {
				if (!AddBit(mask->Arg(0))) return false;
				continue;
			}
			const auto* bit = mask->Arg(0).Resolve().TryInstruction();
			if (bit == nullptr || !AddOne(bit, true)) return false;
		}
		return true;
	}

	[[nodiscard]] bool Has(Term term) const { return std::ranges::binary_search(m_terms, term); }
	[[nodiscard]] bool Includes(const Terms& other) const { return std::ranges::includes(m_terms, other.m_terms); }
	[[nodiscard]] bool Empty() const { return m_terms.empty(); }

	[[nodiscard]] Terms Without(const Terms& other) const {
		Terms rest;
		std::ranges::set_difference(m_terms, other.m_terms, std::back_inserter(rest.m_terms));
		return rest;
	}

	[[nodiscard]] Terms With(const Terms& other) const {
		Terms all;
		std::ranges::set_union(m_terms, other.m_terms, std::back_inserter(all.m_terms));
		return all;
	}

	bool operator==(const Terms&) const = default;

private:
	bool AddOne(const Inst* inst, bool inverted) {
		while (inst->GetOpcode() == Op::LogicalNot) {
			inst = inst->Arg(0).Resolve().TryInstruction();
			if (inst == nullptr) return false;
			inverted = !inverted;
		}
		Add({inst, inverted});
		return true;
	}

	static bool Leaves(Value word, uint32_t index, std::vector<Term>& leaves) {
		word = word.Resolve();
		if (IsWord(word, UINT32_MAX)) return true;
		const auto* inst = word.TryInstruction();
		if (inst == nullptr) return false;
		if (inst->GetOpcode() == Op::BitwiseAnd32) {
			return Leaves(inst->Arg(0), index, leaves) && Leaves(inst->Arg(1), index, leaves);
		}
		bool inverted = false;
		if (inst->GetOpcode() == Op::BitwiseNot32) {
			inverted = true;
			inst     = inst->Arg(0).Resolve().TryInstruction();
			if (inst == nullptr) return false;
		}
		if (inst->GetOpcode() != Op::CompositeExtractU32x4 || !IsWord(inst->Arg(1), index)) return false;
		const auto* mask = Producer(inst->Arg(0), Op::Ballot);
		if (mask == nullptr) return false;
		leaves.push_back({mask, inverted});
		return true;
	}

	std::vector<Term> m_terms;
};

bool CrossesLanes(Op op) {
	switch (op) {
		case Op::Ballot:
		case Op::LiveMask:
		case Op::ReadFirstLane:
		case Op::ReadLane:
		case Op::SubgroupUMinU32:
		case Op::SubgroupUMaxU32:
		case Op::SubgroupOrU32:
		case Op::WriteLane:
		case Op::Permlane16U32:
		case Op::PermuteU32:
		case Op::BpermuteU32:
		case Op::SwizzleU32:
		case Op::DppMoveU32:
		case Op::DppUpdateU32:
		case Op::WqmU64: return true;
		default: return false;
	}
}

bool ReadsMemory(Op op) {
	return BufferAccessOf(op) == BufferAccess::Read || AddressOpcodeInfoOf(op).access == AddressAccess::Read ||
	       op == Op::ReadConst || op == Op::LoadDeviceAddressU32;
}

bool NamesResource(Op op) {
	switch (op) {
		case Op::GetSrtResource:
		case Op::GetBufferResource:
		case Op::GetBufferResourceIndex:
		case Op::GetAddressResource:
		case Op::GetImageResource:
		case Op::GetSamplerResource:
		case Op::MakeImageAddress: return true;
		default: return false;
	}
}

// A branch on a vote takes a lane along although its own answer is no, as long as another lane says yes. The lane may
// also go its own way when nothing on the way changes a value that it uses afterwards. Only lanes with all bits of
// `round` count.
class VoteCheck {
public:
	VoteCheck(const Program& program, const Terms& round, const Inst& vote): m_program(program), m_round(round), m_vote(vote) {}

	bool MayGoAlone() {
		if (!m_asked.AddBit(m_vote.Arg(0)) || !OnlyBranches(m_vote)) return false;
		bool enter = false;
		for (auto* block: m_program.blocks) {
			bool        side = true;
			const auto* bit  = block->condition.IsEmpty() ? nullptr : block->condition.Resolve().TryInstruction();
			while (bit != nullptr && bit->GetOpcode() == Op::LogicalNot) {
				side = !side;
				bit  = bit->Arg(0).Resolve().TryInstruction();
			}
			if (bit != &m_vote) continue;
			if (m_voter != nullptr) return false;
			m_voter = block;
			enter   = side;
		}
		if (m_voter == nullptr || m_voter->terminator.kind != CFG::TerminatorKind::ConditionalBranch) return false;
		const auto& term = m_voter->terminator;
		auto*       work = enter ? term.true_block : term.false_block;
		auto*       skip = enter ? term.false_block : term.true_block;
		if (work == skip) return false;
		FindLoop();
		if (m_header != nullptr && !InLoop(skip)) return MayLeaveLoop();
		return skip == term.merge_block && MaySkip(work, skip);
	}

private:
	using Assumed = std::set<std::pair<const Inst*, const Inst*>>;

	static bool OnlyBranches(const Inst& bit) {
		return std::ranges::all_of(bit.Uses(), [](const Use& use) {
			return use.user->GetOpcode() == Op::Reference ||
			       (use.user->GetOpcode() == Op::LogicalNot && OnlyBranches(*use.user));
		});
	}

	[[nodiscard]] size_t IndexOf(const Block* block) const {
		return static_cast<size_t>(std::ranges::find(m_program.blocks, block) - m_program.blocks.begin());
	}

	[[nodiscard]] bool InLoop(const Block* block) const {
		const auto at = IndexOf(block);
		return at >= m_first && at <= m_last;
	}

	[[nodiscard]] bool InLoop(const Inst& inst) const {
		return m_header != nullptr && inst.Parent() != nullptr && InLoop(inst.Parent());
	}

	void FindLoop() {
		const auto voter = IndexOf(m_voter);
		for (size_t at = 0; at <= voter; ++at) {
			const auto& term = m_program.blocks[at]->terminator;
			if (!term.loop_header) continue;
			const auto last = IndexOf(term.continue_block);
			if (last < voter || last >= m_program.blocks.size()) continue;
			m_header = m_program.blocks[at];
			m_latch  = term.continue_block;
			m_first  = at;
			m_last   = last;
		}
	}

	// The blocks between the vote and the place where the lanes meet again
	bool MaySkip(Block* work, const Block* skip) {
		std::vector<Block*> pending {work};
		while (!pending.empty()) {
			auto* block = pending.back();
			pending.pop_back();
			if (block == skip || !m_work.insert(block).second) continue;
			if (block == m_voter || block == m_header || block->ImmSuccessors().empty() ||
			    (m_header != nullptr && !InLoop(block))) return false;
			for (auto* next: block->ImmSuccessors()) pending.push_back(next);
		}
		for (const auto& phi: *skip) {
			if (phi.GetOpcode() != Op::Phi) break;
			Value own;
			for (size_t index = 0; index < phi.NumArgs(); ++index) {
				if (phi.PhiBlock(index) == m_voter) own = phi.Arg(index).Resolve();
			}
			if (own.IsEmpty()) return false;
			for (size_t index = 0; index < phi.NumArgs(); ++index) {
				Assumed assumed;
				if (m_work.contains(phi.PhiBlock(index)) && !IsNow(phi.Arg(index), Chosen(own), assumed)) return false;
			}
		}
		return true;
	}

	// One more round of the loop must not change what a lane that votes no takes out of it, and it votes no again
	bool MayLeaveLoop() {
		std::unordered_set<const Block*> test;
		for (const auto* at = static_cast<const Block*>(m_header); at != m_voter;) {
			const auto& term = at->terminator;
			if (!InLoop(at) || !test.insert(at).second) return false;
			if (at != m_header && term.loop_header) return false;
			if (term.kind == CFG::TerminatorKind::Branch) {
				at = term.true_block;
			} else if (term.kind == CFG::TerminatorKind::ConditionalBranch && at != m_header && term.merge_block != nullptr) {
				at = term.merge_block;
			} else {
				return false;
			}
		}
		for (auto at = m_first; at <= m_last; ++at) {
			const auto* block = m_program.blocks[at];
			if (block->ImmSuccessors().empty()) return false;
			for (const auto* next: block->ImmSuccessors()) {
				if (!InLoop(next) && block != m_voter) return false;
			}
			m_work.insert(block);
		}
		for (const auto* predecessor: m_header->ImmPredecessors()) {
			if (InLoop(predecessor) != (predecessor == m_latch)) return false;
		}
		if (!IsNextFalse(m_vote.Arg(0))) return false;
		const auto keeps = [&](Value value) {
			if (value.IsEmpty()) return true;
			value            = value.Resolve();
			const auto* inst = value.TryInstruction();
			Assumed     same;
			return inst == nullptr || !InLoop(*inst) || IsNext(value, value, same);
		};
		for (const auto* block: m_program.blocks) {
			if (InLoop(block)) continue;
			if (!keeps(block->condition) || !keeps(block->indirect_target)) return false;
			for (const auto& inst: *block) {
				for (size_t index = 0; index < inst.NumArgs(); ++index) {
					if (!keeps(inst.Arg(index))) return false;
				}
			}
		}
		return true;
	}

	[[nodiscard]] Value Next(const Inst& phi) const {
		for (size_t index = 0; index < phi.NumArgs(); ++index) {
			if (phi.PhiBlock(index) == m_latch) return phi.Arg(index).Resolve();
		}
		return {};
	}

	// "Now" is after the vote, for a lane that said no

	[[nodiscard]] bool IsFalse(Value bit) const {
		bit = bit.Resolve();
		if (bit.IsImmediate()) return bit.GetType() == Type::U1 && !bit.U1();
		const auto* inst = bit.TryInstruction();
		if (inst == nullptr) return false;
		Terms terms;
		if (terms.AddBit(bit) && terms.Includes(m_asked)) return true;
		switch (inst->GetOpcode()) {
			case Op::LogicalAnd: return IsFalse(inst->Arg(0)) || IsFalse(inst->Arg(1));
			case Op::LogicalOr: return IsFalse(inst->Arg(0)) && IsFalse(inst->Arg(1));
			case Op::LogicalNot: return IsTrue(inst->Arg(0));
			default: return false;
		}
	}

	[[nodiscard]] bool IsTrue(Value bit) const {
		bit = bit.Resolve();
		if (bit.IsImmediate()) return bit.GetType() == Type::U1 && bit.U1();
		const auto* inst = bit.TryInstruction();
		if (inst == nullptr) return false;
		Terms terms;
		if (terms.AddBit(bit) && m_round.Includes(terms)) return true;
		switch (inst->GetOpcode()) {
			case Op::LogicalAnd: return IsTrue(inst->Arg(0)) && IsTrue(inst->Arg(1));
			case Op::LogicalOr: return IsTrue(inst->Arg(0)) || IsTrue(inst->Arg(1));
			case Op::LogicalNot: return IsFalse(inst->Arg(0));
			default: return false;
		}
	}

	[[nodiscard]] Value Chosen(Value value) const {
		while (true) {
			value            = value.Resolve();
			const auto* inst = value.TryInstruction();
			if (inst == nullptr || !IsSelect(inst->GetOpcode())) return value;
			if (IsFalse(inst->Arg(0))) {
				value = inst->Arg(2);
			} else if (IsTrue(inst->Arg(0))) {
				value = inst->Arg(1);
			} else {
				return value;
			}
		}
	}

	bool IsNow(Value value, Value expected, Assumed& assumed) const {
		value = Chosen(value);
		if (value == expected) return true;
		const auto* inst = value.TryInstruction();
		if (inst == nullptr || !m_work.contains(inst->Parent()) || inst->Parent() == m_header) return false;
		if (IsSelect(inst->GetOpcode())) {
			return IsNow(inst->Arg(1), expected, assumed) && IsNow(inst->Arg(2), expected, assumed);
		}
		if (inst->GetOpcode() != Op::Phi) return false;
		if (!assumed.emplace(inst, nullptr).second) return true;
		for (size_t index = 0; index < inst->NumArgs(); ++index) {
			if (!IsNow(inst->Arg(index), expected, assumed)) return false;
		}
		return true;
	}

	// "Next" is the same place one round later

	[[nodiscard]] bool IsNextFalse(Value bit) const {
		bit = bit.Resolve();
		if (bit.IsImmediate()) return bit.GetType() == Type::U1 && !bit.U1();
		const auto* inst = bit.TryInstruction();
		if (inst == nullptr || !InLoop(*inst)) return false;
		if (inst->GetOpcode() == Op::Phi) return inst->Parent() == m_header && IsFalse(Next(*inst));
		if (inst->GetOpcode() == Op::LogicalAnd) {
			return IsNextFalse(inst->Arg(0)) || IsNextFalse(inst->Arg(1));
		}
		if (inst->GetOpcode() == Op::LogicalOr) {
			return IsNextFalse(inst->Arg(0)) && IsNextFalse(inst->Arg(1));
		}
		return false;
	}

	// Whether `value` has one round later the value that `expected` has now
	bool IsNext(Value value, Value expected, Assumed& assumed) const {
		value            = value.Resolve();
		const auto* inst = value.TryInstruction();
		if (inst == nullptr || !InLoop(*inst)) return value == expected;
		if (!assumed.emplace(inst, expected.TryInstruction()).second) return true;
		if (inst->GetOpcode() == Op::Phi) {
			Assumed now;
			return inst->Parent() == m_header && IsNow(Next(*inst), expected, now);
		}
		if (IsSelect(inst->GetOpcode()) && IsNextFalse(inst->Arg(0))) return IsNext(inst->Arg(2), expected, assumed);
		if (!(value == expected)) return false;
		for (size_t index = 0; index < inst->NumArgs(); ++index) {
			if (!IsNext(inst->Arg(index), inst->Arg(index).Resolve(), assumed)) return false;
		}
		return true;
	}

	const Program&                   m_program;
	const Terms&                     m_round;
	const Inst&                      m_vote;
	Terms                            m_asked;
	Block*                           m_voter  = nullptr;
	Block*                           m_header = nullptr;
	Block*                           m_latch  = nullptr;
	size_t                           m_first  = 0;
	size_t                           m_last   = 0;
	std::unordered_set<const Block*> m_work;
};

class Matcher {
public:
	Matcher(Program& program, Block& header, WaterfallLoops::Loop& loop)
	    : m_program(program), m_header(header), m_loop(loop), m_wide(program.wave_size == 64u) {}

	// Whether the loop takes the first lane that is left and removes the lanes it has served
	bool IsWaterfall() {
		const auto& term = m_header.terminator;
		m_first          = IndexOf(&m_header);
		m_last           = IndexOf(term.continue_block);
		auto* before     = static_cast<Block*>(nullptr);
		if (term.merge_block == nullptr || m_last >= m_program.blocks.size() || m_last < m_first) return false;
		for (auto* predecessor: m_header.ImmPredecessors()) {
			auto*& side = Inside(predecessor) ? m_latch : before;
			if (side != nullptr) return false;
			side = predecessor;
		}
		if (m_latch == nullptr || before == nullptr || !FindLanesLeft(term.merge_block)) return false;
		m_loop.header = &m_header;
		m_loop.latch  = m_latch;
		m_loop.merge  = term.merge_block;
		return true;
	}

	// Why the loop has to keep its rounds, or nullptr
	const char* Match() {
		if (const auto* refusal = MatchMasks(); refusal != nullptr) return refusal;
		if (const auto* refusal = MatchBlocks(); refusal != nullptr) return refusal;
		if (const auto* refusal = MatchLanes(); refusal != nullptr) return refusal;
		if (const auto* refusal = MatchRounds(); refusal != nullptr) return refusal;
		if (const auto* refusal = MatchInstructions(); refusal != nullptr) return refusal;
		return MatchResults();
	}

private:
	[[nodiscard]] size_t IndexOf(const Block* block) const {
		return static_cast<size_t>(std::ranges::find(m_program.blocks, block) - m_program.blocks.begin());
	}

	[[nodiscard]] bool Inside(const Block* block) const {
		const auto at = IndexOf(block);
		return at >= m_first && at <= m_last;
	}

	[[nodiscard]] bool Inside(Value value) const {
		const auto* inst = value.Resolve().TryInstruction();
		return inst != nullptr && inst->Parent() != nullptr && Inside(inst->Parent());
	}

	[[nodiscard]] std::span<Block* const> LoopBlocks() const {
		return std::span(m_program.blocks).subspan(m_first, m_last - m_first + 1u);
	}

	[[nodiscard]] Value Carried(const Inst& phi, bool back) const {
		for (size_t index = 0; index < phi.NumArgs(); ++index) {
			if ((phi.PhiBlock(index) == m_latch) == back) return phi.Arg(index).Resolve();
		}
		return {};
	}

	// left = left & ~served, for one word
	bool SplitLeft(Value next, Inst*& left, Value& served) const {
		next             = next.Resolve();
		const auto* inst = next.TryInstruction();
		if (inst == nullptr) return false;
		const auto carried = [&](Value value) {
			const auto* phi = Producer(value, Op::Phi);
			return phi != nullptr && phi->Parent() == &m_header && phi->NumArgs() == 2u && Carried(*phi, true) == next;
		};
		if (inst->GetOpcode() != Op::BitwiseAnd32 && inst->GetOpcode() != Op::BitwiseXor32) return false;
		served = OtherOperand(*inst, carried);
		if (served.IsEmpty()) return false;
		left = (carried(inst->Arg(0)) ? inst->Arg(0) : inst->Arg(1)).Resolve().TryInstruction();
		if (inst->GetOpcode() == Op::BitwiseXor32) return true;
		const auto* removed = Producer(served, Op::BitwiseNot32);
		if (removed == nullptr) return false;
		served = removed->Arg(0).Resolve();
		return true;
	}

	[[nodiscard]] bool IsFirstLaneLeft(Value lane) const {
		const auto* masked = Producer(lane, Op::BitwiseAnd32);
		if (masked == nullptr) return false;
		const auto index = OtherOperand(*masked, [&](Value value) {
			return value.IsImmediate() && value.GetType() == Type::U32 &&
			       (value.U32() & (m_program.wave_size - 1u)) == m_program.wave_size - 1u;
		});
		const auto first_of = [](Value value, const Inst* word) {
			const auto* find = Producer(value, Op::FindILsb32);
			return find != nullptr && find->Arg(0).Resolve().TryInstruction() == word;
		};
		if (index.IsEmpty()) return false;
		if (!m_wide) return first_of(index, m_left[0]);
		const auto* lowest = Producer(index, Op::UMin32);
		if (lowest == nullptr) return false;
		const auto high = OtherOperand(*lowest, [&](Value value) { return first_of(value, m_left[0]); });
		const auto* moved = high.IsEmpty() ? nullptr : Producer(high, Op::BitwiseOr32);
		if (moved == nullptr) return false;
		const auto low = OtherOperand(*moved, [](Value value) { return IsWord(value, 32u); });
		return !low.IsEmpty() && first_of(low, m_left[1]);
	}

	bool FindLanesLeft(const Block* merge) {
		const auto& term = m_latch->terminator;
		if (term.kind != CFG::TerminatorKind::ConditionalBranch || m_latch->condition.IsEmpty()) return false;
		bool stay = term.true_block == &m_header;
		if ((stay ? term.false_block : term.true_block) != merge || (!stay && term.false_block != &m_header)) return false;
		auto* test = m_latch->condition.Resolve().TryInstruction();
		while (test != nullptr && (test->GetOpcode() == Op::LogicalNot || test->GetOpcode() == Op::ConditionRef)) {
			stay ^= test->GetOpcode() == Op::LogicalNot;
			test = test->Arg(0).Resolve().TryInstruction();
		}
		if (test == nullptr || test->GetOpcode() != (stay ? Op::INotEqual32 : Op::IEqual32)) return false;
		const auto any = OtherOperand(*test, [](Value value) { return IsWord(value, 0u); });
		if (any.IsEmpty()) return false;
		if (!m_wide) return SplitLeft(any, m_left[0], m_served[0]) && FindReads();
		const auto* both = Producer(any, Op::BitwiseOr32);
		if (both == nullptr || !SplitLeft(both->Arg(0), m_left[0], m_served[0]) ||
		    !SplitLeft(both->Arg(1), m_left[1], m_served[1])) return false;
		if (FindReads()) return true;
		std::swap(m_left[0], m_left[1]);
		std::swap(m_served[0], m_served[1]);
		return FindReads();
	}

	bool FindReads() {
		for (auto* block: LoopBlocks()) {
			for (auto& inst: *block) {
				if (inst.GetOpcode() == Op::ReadLane && IsFirstLaneLeft(inst.Arg(1))) m_loop.reads.push_back(&inst);
			}
		}
		return !m_loop.reads.empty();
	}

	const char* MatchMasks() {
		if (!m_removed.AddWords(m_served[0], m_served[1], m_wide)) return "the lanes a round removes have an unknown mask";
		if (!m_entered.AddWords(Carried(*m_left[0], false), m_wide ? Carried(*m_left[1], false) : Value {}, m_wide)) {
			return "the lanes left at first have an unknown mask";
		}
		for (auto* read: m_loop.reads) {
			const auto own = read->Arg(0).Resolve();
			if (Inside(own)) return "the value of the first lane changes in the loop";
			Inst* compare = nullptr;
			for (const auto& use: read->Uses()) {
				if (use.user->GetOpcode() != Op::IEqual32 || !m_removed.Has({use.user, false})) continue;
				if (use.user->Arg(use.operand ^ 1u).Resolve() == own) compare = use.user;
			}
			if (compare == nullptr) return "a value of the first lane is not compared with the lane's own";
			m_loop.compares.push_back(compare);
			m_same.Add({compare, false});
		}
		return nullptr;
	}

	const char* MatchBlocks() {
		std::unordered_set<const Block*> seen;
		auto*                            at = &m_header;
		while (true) {
			if (!Inside(at) || !seen.insert(at).second) return "the loop is not a chain of blocks";
			m_outer.push_back(at);
			if (at == m_latch) break;
			const auto& term = at->terminator;
			if (term.kind == CFG::TerminatorKind::Branch) {
				at = term.true_block;
				continue;
			}
			auto* skip = term.merge_block;
			if (term.kind != CFG::TerminatorKind::ConditionalBranch || at->condition.IsEmpty() || term.loop_header ||
			    skip == nullptr || (term.true_block != skip) == (term.false_block != skip)) {
				return "the loop branches in another way";
			}
			bool  enter = term.true_block != skip;
			auto* vote  = at->condition.Resolve().TryInstruction();
			while (vote != nullptr && vote->GetOpcode() == Op::LogicalNot) {
				enter = !enter;
				vote  = vote->Arg(0).Resolve().TryInstruction();
			}
			if (vote == nullptr || vote->GetOpcode() != Op::ConditionRef || !enter || !VotesForAny(*vote)) {
				return "the body does not depend on the lanes of the round";
			}
			Terms lanes;
			if (!lanes.AddBit(vote->Arg(0))) return "the body does not depend on the lanes of the round";
			if (m_loop.votes.empty()) {
				m_round = lanes;
			} else if (!(m_round == lanes)) {
				return "two parts of the body run for different lanes";
			}
			m_loop.votes.push_back(vote);
			if (!AddBody(at, term.true_block == skip ? term.false_block : term.true_block, skip)) {
				return "the body is entered or left in another way";
			}
			at = skip;
		}
		if (m_loop.votes.empty()) return "no branch skips the body";
		if (m_outer.size() + m_loop.body.size() != m_last - m_first + 1u) return "the loop has blocks out of reach";
		return nullptr;
	}

	static bool VotesForAny(const Inst& vote) {
		const auto kind = vote.Flags<CFG::BranchCondition>();
		return kind == CFG::BranchCondition::ExecNonZero || kind == CFG::BranchCondition::VccNonZero;
	}

	bool AddBody(const Block* from, Block* entry, const Block* exit) {
		const auto          begin = m_loop.body.size();
		std::vector<Block*> pending {entry};
		while (!pending.empty()) {
			auto* block = pending.back();
			pending.pop_back();
			if (block == exit || InBody(block)) continue;
			if (!Inside(block) || block == &m_header || block == m_latch) return false;
			m_loop.body.push_back(block);
			for (auto* next: block->ImmSuccessors()) pending.push_back(next);
			if (block->ImmSuccessors().empty()) return false;
		}
		for (auto at = begin; at < m_loop.body.size(); ++at) {
			for (const auto* predecessor: m_loop.body[at]->ImmPredecessors()) {
				if (!InBody(predecessor) && (predecessor != from || m_loop.body[at] != entry)) return false;
			}
		}
		return true;
	}

	[[nodiscard]] bool InBody(const Block* block) const {
		return std::ranges::find(m_loop.body, block) != m_loop.body.end();
	}

	const char* MatchLanes() {
		if (!m_round.Includes(m_same)) return "the body also runs for lanes with another value";
		const auto lanes = m_round.Without(m_same);
		if (!lanes.Includes(m_entered)) return "the body can run for lanes that were not left at first";
		if (!lanes.Includes(m_removed.Without(m_same))) return "a round removes other lanes than it serves";
		if (lanes.Empty()) {
			m_loop.lanes = Value(true);
		}
		for (auto* block: LoopBlocks()) {
			for (auto& inst: *block) {
				if (inst.GetType() != Type::U1 || !IsRound(Value(&inst))) continue;
				m_loop.masks.push_back(&inst);
				if (!m_loop.lanes.IsEmpty() || inst.GetOpcode() != Op::LogicalAnd) continue;
				for (size_t index = 0; index < 2u; ++index) {
					Terms side;
					if (!Inside(inst.Arg(index)) && side.AddBit(inst.Arg(index)) && side == lanes) {
						m_loop.lanes = inst.Arg(index).Resolve();
					}
				}
			}
		}
		return m_loop.lanes.IsEmpty() ? "the lanes of the loop are not one value" : nullptr;
	}

	// Whether the bit is set for the lanes of the round, and only for them
	[[nodiscard]] bool IsRound(Value bit) const {
		bit              = bit.Resolve();
		const auto* inst = bit.TryInstruction();
		if (inst == nullptr || (inst->GetOpcode() != Op::LogicalAnd && inst->GetOpcode() != Op::IEqual32)) return false;
		Terms terms;
		return terms.AddBit(bit) && terms == m_round;
	}

	// Everything that only counts the lanes left goes away with the rounds
	const char* MatchRounds() {
		std::vector<Inst*> pending {m_left[0]};
		if (m_wide) pending.push_back(m_left[1]);
		for (auto* block: m_outer) {
			for (auto& inst: *block) {
				if (inst.GetOpcode() == Op::Ballot) pending.push_back(&inst);
			}
		}
		while (!pending.empty()) {
			auto* inst = pending.back();
			pending.pop_back();
			if (!m_loop.rounds.insert(inst).second) continue;
			for (const auto& use: inst->Uses()) {
				auto* user = use.user;
				if (user->Parent() == nullptr || !Inside(user->Parent()) || InBody(user->Parent())) {
					return "the lanes left are used for something else";
				}
				if (std::ranges::find(m_loop.reads, user) != m_loop.reads.end()) continue;
				switch (user->GetOpcode()) {
					case Op::Phi:
						if (user != m_left[0] && user != m_left[1]) return "the lanes left are used for something else";
						break;
					case Op::FindILsb32:
					case Op::UMin32:
					case Op::BitwiseOr32:
					case Op::BitwiseAnd32:
					case Op::BitwiseXor32:
					case Op::BitwiseNot32:
					case Op::CompositeExtractU32x4:
					case Op::IEqual32:
					case Op::INotEqual32:
					case Op::LogicalNot:
					case Op::ConditionRef:
					case Op::Reference: break;
					default: return "the lanes left are used for something else";
				}
				pending.push_back(user);
			}
		}
		for (const auto* block: m_program.blocks) {
			if (block == m_latch) continue;
			for (const auto& value: {block->condition, block->indirect_target}) {
				if (!value.IsEmpty() && m_loop.rounds.contains(value.Resolve().TryInstruction())) {
					return "the lanes left are used for something else";
				}
			}
		}
		return nullptr;
	}

	const char* MatchInstructions() {
		for (auto* block: m_outer) {
			for (auto& inst: *block) {
				const auto op = inst.GetOpcode();
				if (op == Op::Phi || op == Op::Reference || op == Op::LaneId || ComputesPerLane(op) ||
				    m_loop.rounds.contains(&inst) || std::ranges::find(m_loop.reads, &inst) != m_loop.reads.end() ||
				    std::ranges::find(m_loop.votes, &inst) != m_loop.votes.end()) continue;
				return "work outside of the part that depends on the lanes of the round";
			}
		}
		for (auto* block: m_loop.body) {
			for (auto& inst: *block) {
				const auto op = inst.GetOpcode();
				if (CrossesLanes(op)) return "lanes exchange values in the body";
				if (op == Op::ConditionRef) {
					const auto kind = inst.Flags<CFG::BranchCondition>();
					if (kind == CFG::BranchCondition::ScalarInstruction) continue;
					const bool scalar = kind == CFG::BranchCondition::SccZero || kind == CFG::BranchCondition::SccNonZero;
					std::unordered_set<const Inst*> assumed;
					if (!scalar && !SameInRound(inst.Arg(0), assumed) && !VoteCheck(m_program, m_round, inst).MayGoAlone()) {
						return "the lanes of a round vote in the body";
					}
					m_loop.votes.push_back(&inst);
					continue;
				}
				if (op == Op::Phi || op == Op::Reference || op == Op::LoopGuardMark || op == Op::LaneId ||
				    op == Op::GetUserData || op == Op::GetBuiltin || ComputesPerLane(op) || ReadsMemory(op) ||
				    NamesResource(op)) continue;
				if (HasSideEffects(op)) return "the body writes";
				if (SharedAccessOf(op) != SharedAccess::None) return "the body uses workgroup memory";
				if (ImageOpcodeInfoOf(op).access != ImageAccess::None) {
					if (m_program.stage == ShaderType::Pixel) return "the body samples an image";
					continue;
				}
				return "the body does something unknown";
			}
		}
		return nullptr;
	}

	// Whether all lanes of one round have the same value: only the value of the first lane, values of scalar
	// instructions and constants go into it
	bool SameInRound(Value value, std::unordered_set<const Inst*>& assumed) const {
		value = value.Resolve();
		if (value.IsImmediate()) return true;
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return false;
		if (!assumed.insert(inst).second || IsRound(value)) return true;
		const auto op = inst->GetOpcode();
		switch (op) {
			case Op::Ballot:
			case Op::ReadLane:
			case Op::ReadFirstLane:
			case Op::ReadConst:
			case Op::ReadConstBuffer:
			case Op::GetUserData: return true;
			case Op::GetBuiltin: {
				const auto kind = static_cast<StageInputKind>(inst->Arg(0).U32());
				return kind == StageInputKind::WorkgroupId || kind == StageInputKind::NumWorkgroups;
			}
			case Op::ConditionRef:
				if (inst->Flags<CFG::BranchCondition>() != CFG::BranchCondition::ScalarInstruction) return true;
				break;
			case Op::Phi: break;
			default:
				if (IsSelect(op) && IsRound(inst->Arg(0))) return SameInRound(inst->Arg(1), assumed);
				if (!ComputesPerLane(op)) return false;
				break;
		}
		for (size_t index = 0; index < inst->NumArgs(); ++index) {
			if (!SameInRound(inst->Arg(index), assumed)) return false;
		}
		return true;
	}

	// Whether the bit is never set for a lane that is not in the round
	bool OnlyInRound(Value bit, std::unordered_set<const Inst*>& assumed) const {
		bit = bit.Resolve();
		if (bit.IsImmediate()) return bit.GetType() == Type::U1 && !bit.U1();
		const auto* inst = bit.TryInstruction();
		if (inst == nullptr) return false;
		Terms terms;
		if (terms.AddBit(bit) && terms.Includes(m_round)) return true;
		switch (inst->GetOpcode()) {
			case Op::LogicalAnd: {
				const auto before = assumed;
				if (OnlyInRound(inst->Arg(0), assumed)) return true;
				assumed = before;
				return OnlyInRound(inst->Arg(1), assumed);
			}
			case Op::LogicalOr: return OnlyInRound(inst->Arg(0), assumed) && OnlyInRound(inst->Arg(1), assumed);
			case Op::Phi:
				if (!InBody(inst->Parent())) return false;
				if (!assumed.insert(inst).second) return true;
				for (size_t index = 0; index < inst->NumArgs(); ++index) {
					if (!OnlyInRound(inst->Arg(index), assumed)) return false;
				}
				return true;
			default: return false;
		}
	}

	// Whether a lane that is not in the round still has the value of `phi` in `value`
	bool Keeps(Value value, const Inst& phi, std::unordered_set<const Inst*>& assumed) const {
		value            = value.Resolve();
		const auto* inst = value.TryInstruction();
		if (inst == &phi) return true;
		if (inst == nullptr || !Inside(value)) return false;
		if (!assumed.insert(inst).second) return true;
		const auto op = inst->GetOpcode();
		if (op == Op::Phi) {
			for (size_t index = 0; index < inst->NumArgs(); ++index) {
				if (!Keeps(inst->Arg(index), phi, assumed)) return false;
			}
			return true;
		}
		if (!IsSelect(op)) return false;
		std::unordered_set<const Inst*> bits;
		return Keeps(inst->Arg(2), phi, assumed) && (OnlyInRound(inst->Arg(0), bits) || Keeps(inst->Arg(1), phi, assumed));
	}

	// Whether the value never changes: only the value from before the loop goes into it
	bool Constant(Value value, Value entry, std::unordered_set<const Inst*>& assumed) const {
		value = value.Resolve();
		if (value == entry) return true;
		const auto* inst = value.TryInstruction();
		if (inst == nullptr || !Inside(value) || inst->GetOpcode() != Op::Phi) return false;
		if (!assumed.insert(inst).second) return true;
		for (size_t index = 0; index < inst->NumArgs(); ++index) {
			if (!Constant(inst->Arg(index), entry, assumed)) return false;
		}
		return true;
	}

	const char* MatchResults() {
		std::unordered_set<const Inst*> results;
		for (auto& phi: m_header) {
			if (phi.GetOpcode() != Op::Phi) break;
			if (&phi == m_left[0] || &phi == m_left[1]) continue;
			if (phi.NumArgs() != 2u) return "a carried value has another shape";
			const auto                      next = Carried(phi, true);
			std::unordered_set<const Inst*> kept, constant;
			if (!Keeps(next, phi, kept) && !Constant(Value(&phi), Carried(phi, false), constant)) {
				return "a round changes a value of lanes it does not serve";
			}
			if (const auto* inst = next.TryInstruction(); inst != nullptr) results.insert(inst);
		}
		const auto leaves = [&](Value value) {
			const auto* inst = value.IsEmpty() ? nullptr : value.Resolve().TryInstruction();
			return inst != nullptr && Inside(Value(value.Resolve())) && !results.contains(inst);
		};
		for (size_t at = 0; at < m_program.blocks.size(); ++at) {
			if (at >= m_first && at <= m_last) continue;
			auto* block = m_program.blocks[at];
			if (leaves(block->condition) || leaves(block->indirect_target)) return "a value of the last round is used later";
			for (const auto& inst: *block) {
				for (size_t index = 0; index < inst.NumArgs(); ++index) {
					if (leaves(inst.Arg(index))) return "a value of the last round is used later";
				}
			}
		}
		return nullptr;
	}

	Program&              m_program;
	Block&                m_header;
	WaterfallLoops::Loop& m_loop;
	const bool            m_wide;
	size_t                m_first = 0;
	size_t                m_last  = 0;
	Block*                m_latch = nullptr;
	Inst*                 m_left[2] {};
	Value                 m_served[2];
	Terms                 m_removed;
	Terms                 m_entered;
	Terms                 m_same;
	Terms                 m_round;
	std::vector<Block*>   m_outer;
};

// The body only runs for lanes that need it, so its masks are set
void DropMasks(WaterfallLoops::Loop& loop) {
	const std::unordered_set<const Block*> body(loop.body.begin(), loop.body.end());
	for (auto* mask: loop.masks) {
		const auto uses = mask->Uses();
		for (const auto& use: uses) {
			if (body.contains(use.user->Parent())) use.user->SetArg(use.operand, Value(true));
		}
	}
	for (auto* mask: loop.masks) mask->ReplaceUsesWith(loop.lanes.Resolve());
	const auto constant = [](Value value, bool expected) {
		value = value.Resolve();
		return value.IsImmediate() && value.GetType() == Type::U1 && value.U1() == expected;
	};
	for (bool changed = true; changed;) {
		changed = false;
		for (auto* block: loop.body) {
			for (auto& inst: *block) {
				const auto op = inst.GetOpcode();
				Value      result;
				if (IsSelect(op)) {
					if (constant(inst.Arg(0), true)) result = inst.Arg(1).Resolve();
					if (constant(inst.Arg(0), false)) result = inst.Arg(2).Resolve();
				} else if (op == Op::LogicalAnd || op == Op::LogicalOr) {
					const bool neutral = op == Op::LogicalAnd;
					for (size_t index = 0; index < 2u && result.IsEmpty(); ++index) {
						if (constant(inst.Arg(index), neutral)) result = inst.Arg(index ^ 1u).Resolve();
						if (constant(inst.Arg(index), !neutral)) result = Value(!neutral);
					}
				} else if (op == Op::LogicalNot) {
					if (constant(inst.Arg(0), true)) result = Value(false);
					if (constant(inst.Arg(0), false)) result = Value(true);
				}
				if (result.IsEmpty() || result == Value(&inst)) continue;
				inst.ReplaceUsesWith(result);
				changed = true;
			}
		}
	}
}

void FlattenLoop(WaterfallLoops::Loop& loop) {
	for (auto* read: loop.reads) {
		const auto own = read->Arg(0).Resolve();
		read->ReplaceUsesWith(own);
	}
	DropMasks(loop);
	for (auto* compare: loop.compares) {
		if (compare->GetOpcode() == Op::IEqual32) compare->ReplaceUsesWith(Value(true));
	}
	for (auto* vote: loop.votes) {
		if (vote->GetOpcode() == Op::ConditionRef) vote->SetFlags(CFG::BranchCondition::ScalarInstruction);
	}
	for (auto& phi: *loop.header) {
		if (phi.GetOpcode() != Op::Phi) break;
		const auto entry = phi.Arg(phi.PhiBlock(0) == loop.latch ? 1u : 0u).Resolve();
		phi.ReplaceUsesWith(entry);
	}
	std::erase_if(loop.latch->Instructions(), [](Inst& inst) {
		const bool counts = inst.GetOpcode() == Op::Reference || inst.GetOpcode() == Op::LoopGuardMark;
		if (counts) inst.Invalidate();
		return counts;
	});
	auto& latch       = loop.latch->terminator;
	latch.kind        = CFG::TerminatorKind::Branch;
	latch.true_block  = loop.merge;
	latch.false_block = nullptr;
	latch.merge_block = nullptr;
	loop.latch->condition = Value {};
	loop.latch->RemoveBranch(loop.header);
	auto& header          = loop.header->terminator;
	header.loop_header    = false;
	header.merge_block    = nullptr;
	header.continue_block = nullptr;
}

}

WaterfallLoops::WaterfallLoops()                                     = default;
WaterfallLoops::~WaterfallLoops()                                    = default;
WaterfallLoops::WaterfallLoops(WaterfallLoops&&) noexcept            = default;
WaterfallLoops& WaterfallLoops::operator=(WaterfallLoops&&) noexcept = default;

WaterfallLoops WaterfallLoops::Find(Program& program) {
	WaterfallLoops result;
	if (program.dispatcher_fallback) return result;
	for (auto* block: program.blocks) {
		if (!block->terminator.loop_header) continue;
		auto    loop = std::make_unique<Loop>();
		Matcher matcher(program, *block, *loop);
		if (!matcher.IsWaterfall()) continue;
		++result.m_report.found;
		if (const auto* refusal = matcher.Match(); refusal != nullptr) {
			result.m_report.refusals.emplace_back(block->id, refusal);
			continue;
		}
		result.m_loops.push_back(std::move(loop));
	}
	return result;
}

void WaterfallLoops::Flatten(Program& program) {
	if (m_loops.empty()) return;
	for (auto& loop: m_loops) FlattenLoop(*loop);
	m_loops.clear();
	RemoveIdentities(program);
	for (auto* block: program.blocks) {
		const auto* condition = block->condition.TryInstruction();
		if (condition == nullptr || std::ranges::any_of(condition->Uses(), [](const Use& use) {
			    return use.user->GetOpcode() == Op::Reference;
		    })) continue;
		block->AppendNewInst(Op::Reference, {block->condition});
	}
	EliminateDeadCode(program.blocks);
}

}
