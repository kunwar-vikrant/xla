/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/hlo/transforms/expanders/optimization_barrier_expander.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>

#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/simplifiers/tuple_simplifier.h"

namespace xla {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::UnorderedElementsAre;
using OptimizationBarrierExpanderTest = HloHardwareIndependentTestBase;

TEST_F(OptimizationBarrierExpanderTest, RemovesBarrier) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8]) -> f32[8] {
  %p = f32[8] parameter(0)
  %barrier = f32[8] opt-barrier(%p)
  ROOT %neg = f32[8] negate(%barrier)
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_EQ(FindInstruction(module.get(), "barrier"), nullptr);
  ASSERT_OK(module->schedule().Verify());
  ASSERT_OK(module->schedule().Update());
  ASSERT_OK(module->schedule().Verify());

  const HloInstruction* p = FindInstruction(module.get(), "p");
  const HloInstruction* neg = FindInstruction(module.get(), "neg");
  ASSERT_NE(p, nullptr);
  ASSERT_NE(neg, nullptr);
  EXPECT_EQ(neg->operand(0), p);
  EXPECT_THAT(neg->control_predecessors(), IsEmpty());
}

// Copy insertion can order a barrier after readers of its operand (control
// predecessors that consume the operand). Moving those control predecessors
// onto the operand would order the operand after its own consumers, a cycle.
TEST_F(OptimizationBarrierExpanderTest,
       ControlPredecessorConsumingOperandDoesNotCreateCycle) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8]) -> (f32[8], f32[8]) {
  %p = f32[8] parameter(0)
  %copy = f32[8] copy(%p)
  %reader = f32[8] exponential(%copy)
  %barrier = f32[8] opt-barrier(%copy), control-predecessors={%reader}
  %neg = f32[8] negate(%barrier)
  ROOT %t = (f32[8], f32[8]) tuple(%reader, %neg)
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(module->schedule().Verify());
  ASSERT_OK(module->schedule().Update());
  ASSERT_OK(module->schedule().Verify());

  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  const HloInstruction* reader = FindInstruction(module.get(), "reader");
  const HloInstruction* neg = FindInstruction(module.get(), "neg");
  ASSERT_NE(copy, nullptr);
  ASSERT_NE(reader, nullptr);
  ASSERT_NE(neg, nullptr);
  EXPECT_EQ(neg->operand(0), copy);
  EXPECT_THAT(copy->control_predecessors(), IsEmpty());
  EXPECT_THAT(neg->control_predecessors(), ElementsAre(reader));
}

// Control successors of the barrier still run after its operand.
TEST_F(OptimizationBarrierExpanderTest, KeepsControlSuccessorsOnOperand) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8], q: f32[8]) -> (f32[8], f32[8]) {
  %p = f32[8] parameter(0)
  %q = f32[8] parameter(1)
  %copy = f32[8] copy(%p)
  %barrier = f32[8] opt-barrier(%copy)
  %after = f32[8] negate(%q), control-predecessors={%barrier}
  ROOT %t = (f32[8], f32[8]) tuple(%barrier, %after)
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(module->schedule().Verify());
  ASSERT_OK(module->schedule().Update());
  ASSERT_OK(module->schedule().Verify());

  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  const HloInstruction* after = FindInstruction(module.get(), "after");
  ASSERT_NE(copy, nullptr);
  ASSERT_NE(after, nullptr);
  EXPECT_THAT(copy->control_predecessors(), IsEmpty());
  EXPECT_THAT(after->control_predecessors(), ElementsAre(copy));
}

// When a barrier has both a control predecessor and a control successor, their
// relative order stays intact even if the barrier has no data users.
TEST_F(OptimizationBarrierExpanderTest,
       PreservesControlPredecessorToControlSuccessorOrder) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8], q: f32[8]) -> (f32[8], f32[8]) {
  %p = f32[8] parameter(0)
  %q = f32[8] parameter(1)
  %copy = f32[8] copy(%p)
  %reader = f32[8] exponential(%copy)
  %barrier = f32[8] opt-barrier(%copy), control-predecessors={%reader}
  %after = f32[8] negate(%q), control-predecessors={%barrier}
  ROOT %t = (f32[8], f32[8]) tuple(%reader, %after)
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(module->schedule().Verify());
  ASSERT_OK(module->schedule().Update());
  ASSERT_OK(module->schedule().Verify());

  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  const HloInstruction* reader = FindInstruction(module.get(), "reader");
  const HloInstruction* after = FindInstruction(module.get(), "after");
  ASSERT_NE(copy, nullptr);
  ASSERT_NE(reader, nullptr);
  ASSERT_NE(after, nullptr);
  EXPECT_THAT(copy->control_predecessors(), IsEmpty());
  EXPECT_THAT(after->control_predecessors(),
              UnorderedElementsAre(copy, reader));
}

// Chained barriers relay predecessors across intermediate barriers without
// introducing cycles.
TEST_F(OptimizationBarrierExpanderTest,
       ChainedBarriersRelayControlDependencies) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8], q: f32[8]) -> (f32[8], f32[8], f32[8]) {
  %p = f32[8] parameter(0)
  %q = f32[8] parameter(1)
  %copy = f32[8] copy(%p)
  %reader1 = f32[8] exponential(%copy)
  %b1 = f32[8] opt-barrier(%copy), control-predecessors={%reader1}
  %reader2 = f32[8] cosine(%b1)
  %b2 = f32[8] opt-barrier(%b1), control-predecessors={%reader2}
  %neg = f32[8] negate(%b2)
  %after = f32[8] negate(%q), control-predecessors={%b2}
  ROOT %t = (f32[8], f32[8], f32[8]) tuple(%reader2, %neg, %after)
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_EQ(FindInstruction(module.get(), "b1"), nullptr);
  EXPECT_EQ(FindInstruction(module.get(), "b2"), nullptr);
  ASSERT_OK(module->schedule().Verify());
  ASSERT_OK(module->schedule().Update());
  ASSERT_OK(module->schedule().Verify());

  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  const HloInstruction* reader1 = FindInstruction(module.get(), "reader1");
  const HloInstruction* reader2 = FindInstruction(module.get(), "reader2");
  const HloInstruction* neg = FindInstruction(module.get(), "neg");
  const HloInstruction* after = FindInstruction(module.get(), "after");
  ASSERT_NE(copy, nullptr);
  ASSERT_NE(reader1, nullptr);
  ASSERT_NE(reader2, nullptr);
  ASSERT_NE(neg, nullptr);
  ASSERT_NE(after, nullptr);
  EXPECT_THAT(copy->control_predecessors(), IsEmpty());
  EXPECT_EQ(reader2->operand(0), copy);
  EXPECT_EQ(neg->operand(0), copy);
  EXPECT_THAT(reader2->control_predecessors(), ElementsAre(reader1));
  EXPECT_THAT(neg->control_predecessors(),
              UnorderedElementsAre(reader1, reader2));
  EXPECT_THAT(after->control_predecessors(),
              UnorderedElementsAre(copy, reader1, reader2));
}

TEST_F(OptimizationBarrierExpanderTest, ReturnsFalseWhenNoBarriers) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8]) -> f32[8] {
  %p = f32[8] parameter(0)
  ROOT %neg = f32[8] negate(%p)
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_FALSE(changed);
  ASSERT_OK(module->schedule().Verify());
}

TEST_F(OptimizationBarrierExpanderTest, LeavesBarrierInsideFusionUntouched) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

%fused_comp (p0: f32[8]) -> f32[8] {
  %p0 = f32[8] parameter(0)
  %barrier = f32[8] opt-barrier(%p0)
  ROOT %neg = f32[8] negate(%barrier)
}

ENTRY %main (p: f32[8]) -> f32[8] {
  %p = f32[8] parameter(0)
  ROOT %fusion = f32[8] fusion(%p), kind=kLoop, calls=%fused_comp
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_FALSE(changed);
  ASSERT_NE(FindInstruction(module.get(), "barrier"), nullptr);
  ASSERT_OK(module->schedule().Verify());
}

// A ROOT barrier with control predecessors promotes its operand to ROOT cleanly
// in scheduled modules without introducing cycles or dangling control edges.
TEST_F(OptimizationBarrierExpanderTest,
       ExpandsRootBarrierWithControlPredecessors) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8]) -> f32[8] {
  %p = f32[8] parameter(0)
  %copy = f32[8] copy(%p)
  %reader = f32[8] exponential(%copy)
  ROOT %barrier = f32[8] opt-barrier(%copy), control-predecessors={%reader}
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_EQ(FindInstruction(module.get(), "barrier"), nullptr);
  ASSERT_OK(module->schedule().Verify());
  ASSERT_OK(module->schedule().Update());
  ASSERT_OK(module->schedule().Verify());

  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  ASSERT_NE(copy, nullptr);
  EXPECT_EQ(module->entry_computation()->root_instruction(), copy);
  EXPECT_THAT(copy->control_predecessors(), IsEmpty());
}

// Multi-output tuple barrier followed by TupleSimplifier (matching TPU, CPU,
// and GPU post-scheduler pipelines): stepping past GTE users avoids
// TupleSimplifier moving control predecessors backward onto %copy (cycle) and
// preserves the control dependency on downstream consumers.
TEST_F(OptimizationBarrierExpanderTest,
       TupleBarrierFollowedByTupleSimplifierPreservesOrderWithoutCycle) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8], q: f32[8]) -> (f32[8], f32[8], f32[8], f32[8]) {
  %p = f32[8] parameter(0)
  %q = f32[8] parameter(1)
  %copy = f32[8] copy(%p)
  %reader = f32[8] exponential(%copy)
  %tup = (f32[8], f32[8]) tuple(%copy, %q)
  %barrier = (f32[8], f32[8]) opt-barrier(%tup), control-predecessors={%reader}
  %gte0 = f32[8] get-tuple-element(%barrier), index=0
  %gte1 = f32[8] get-tuple-element(%barrier), index=1
  %neg = f32[8] negate(%gte0)
  %abs = f32[8] abs(%gte1)
  %sum = f32[8] add(%gte0, %gte1)
  ROOT %out = (f32[8], f32[8], f32[8], f32[8]) tuple(%reader, %neg, %abs, %sum)
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(module->schedule().Verify());
  ASSERT_OK_AND_ASSIGN(bool simplified, TupleSimplifier().Run(module.get()));
  EXPECT_TRUE(simplified);
  ASSERT_OK(module->schedule().Verify());
  ASSERT_OK(module->schedule().Update());
  ASSERT_OK(module->schedule().Verify());

  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  const HloInstruction* reader = FindInstruction(module.get(), "reader");
  const HloInstruction* neg = FindInstruction(module.get(), "neg");
  const HloInstruction* abs = FindInstruction(module.get(), "abs");
  const HloInstruction* sum = FindInstruction(module.get(), "sum");
  ASSERT_NE(copy, nullptr);
  ASSERT_NE(reader, nullptr);
  ASSERT_NE(neg, nullptr);
  ASSERT_NE(abs, nullptr);
  ASSERT_NE(sum, nullptr);
  EXPECT_EQ(FindInstruction(module.get(), "tup"), nullptr);
  EXPECT_EQ(neg->operand(0), copy);
  EXPECT_THAT(copy->control_predecessors(), IsEmpty());
  EXPECT_THAT(neg->control_predecessors(), ElementsAre(reader));
  EXPECT_THAT(abs->control_predecessors(), ElementsAre(reader));
  EXPECT_THAT(sum->control_predecessors(), ElementsAre(reader));
}

// When a barrier feeds a tuple whose element is immediately extracted by a GTE,
// stepping through the tuple and GTE preserves the control predecessor on the
// consumer even after TupleSimplifier deletes the dead tuple.
TEST_F(OptimizationBarrierExpanderTest,
       ArrayBarrierFeedingTupleFollowedByTupleSimplifierPreservesOrder) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8], q: f32[8]) -> (f32[8], f32[8]) {
  %p = f32[8] parameter(0)
  %q = f32[8] parameter(1)
  %copy = f32[8] copy(%p)
  %reader = f32[8] exponential(%copy)
  %barrier = f32[8] opt-barrier(%copy), control-predecessors={%reader}
  %tup = (f32[8], f32[8]) tuple(%barrier, %q)
  %gte = f32[8] get-tuple-element(%tup), index=0
  %neg = f32[8] negate(%gte)
  ROOT %out = (f32[8], f32[8]) tuple(%reader, %neg)
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(module->schedule().Verify());
  ASSERT_OK_AND_ASSIGN(bool simplified, TupleSimplifier().Run(module.get()));
  EXPECT_TRUE(simplified);
  ASSERT_OK(module->schedule().Verify());

  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  const HloInstruction* reader = FindInstruction(module.get(), "reader");
  const HloInstruction* neg = FindInstruction(module.get(), "neg");
  ASSERT_NE(copy, nullptr);
  ASSERT_NE(reader, nullptr);
  ASSERT_NE(neg, nullptr);
  EXPECT_EQ(FindInstruction(module.get(), "tup"), nullptr);
  EXPECT_EQ(neg->operand(0), copy);
  EXPECT_THAT(copy->control_predecessors(), IsEmpty());
  EXPECT_THAT(neg->control_predecessors(), ElementsAre(reader));
}

// When a control predecessor consumes the barrier's tuple operand via a GTE,
// neither the tuple nor its elements receive the control predecessor.
TEST_F(OptimizationBarrierExpanderTest,
       TupleOperandConsumedViaGteFollowedByTupleSimplifierDoesNotCycle) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8], q: f32[8]) -> (f32[8], f32[8]) {
  %p = f32[8] parameter(0)
  %q = f32[8] parameter(1)
  %copy = f32[8] copy(%p)
  %tup = (f32[8], f32[8]) tuple(%copy, %q)
  %g0 = f32[8] get-tuple-element(%tup), index=0
  %reader = f32[8] exponential(%g0)
  %barrier = (f32[8], f32[8]) opt-barrier(%tup), control-predecessors={%reader}
  %gte = f32[8] get-tuple-element(%barrier), index=0
  %neg = f32[8] negate(%gte)
  ROOT %out = (f32[8], f32[8]) tuple(%reader, %neg)
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(module->schedule().Verify());
  ASSERT_OK_AND_ASSIGN(bool simplified, TupleSimplifier().Run(module.get()));
  EXPECT_TRUE(simplified);
  ASSERT_OK(module->schedule().Verify());

  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  const HloInstruction* reader = FindInstruction(module.get(), "reader");
  const HloInstruction* neg = FindInstruction(module.get(), "neg");
  ASSERT_NE(copy, nullptr);
  ASSERT_NE(reader, nullptr);
  ASSERT_NE(neg, nullptr);
  EXPECT_EQ(neg->operand(0), copy);
  EXPECT_THAT(copy->control_predecessors(), IsEmpty());
  EXPECT_THAT(neg->control_predecessors(), ElementsAre(reader));
}

// A non-consuming control predecessor scheduled after the operand stays valid
// in the existing schedule immediately after expansion (without Update()).
TEST_F(OptimizationBarrierExpanderTest,
       NonConsumingControlPredecessorScheduledAfterOperandPreservesSchedule) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8], q: f32[8]) -> (f32[8], f32[8]) {
  %p = f32[8] parameter(0)
  %q = f32[8] parameter(1)
  %copy = f32[8] copy(%p)
  %unrelated = f32[8] exponential(%q)
  %barrier = f32[8] opt-barrier(%copy), control-predecessors={%unrelated}
  %neg = f32[8] negate(%barrier)
  ROOT %t = (f32[8], f32[8]) tuple(%unrelated, %neg)
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(module->schedule().Verify());

  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  const HloInstruction* unrelated = FindInstruction(module.get(), "unrelated");
  const HloInstruction* neg = FindInstruction(module.get(), "neg");
  ASSERT_NE(copy, nullptr);
  ASSERT_NE(unrelated, nullptr);
  ASSERT_NE(neg, nullptr);
  EXPECT_THAT(copy->control_predecessors(), IsEmpty());
  EXPECT_THAT(neg->control_predecessors(), ElementsAre(unrelated));
}

// Unscheduled modules also relay control dependencies without forming cycles.
TEST_F(OptimizationBarrierExpanderTest,
       UnscheduledBarrierRelaysControlDependencies) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=false

ENTRY %main (p: f32[8], q: f32[8]) -> (f32[8], f32[8], f32[8]) {
  %p = f32[8] parameter(0)
  %q = f32[8] parameter(1)
  %copy = f32[8] copy(%p)
  %reader = f32[8] exponential(%copy)
  %barrier = f32[8] opt-barrier(%copy), control-predecessors={%reader}
  %neg = f32[8] negate(%barrier)
  %after = f32[8] negate(%q), control-predecessors={%barrier}
  ROOT %t = (f32[8], f32[8], f32[8]) tuple(%reader, %neg, %after)
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(verifier().Run(module.get()));

  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  const HloInstruction* reader = FindInstruction(module.get(), "reader");
  const HloInstruction* neg = FindInstruction(module.get(), "neg");
  const HloInstruction* after = FindInstruction(module.get(), "after");
  ASSERT_NE(copy, nullptr);
  ASSERT_NE(reader, nullptr);
  ASSERT_NE(neg, nullptr);
  ASSERT_NE(after, nullptr);
  EXPECT_THAT(copy->control_predecessors(), IsEmpty());
  EXPECT_THAT(neg->control_predecessors(), ElementsAre(reader));
  EXPECT_THAT(after->control_predecessors(),
              UnorderedElementsAre(copy, reader));
}

// A ROOT tuple user with no downstream users receives relayed control
// predecessors directly, and a GTE control successor steps through to its
// consumer so TupleSimplifier does not create a cycle.
TEST_F(OptimizationBarrierExpanderTest,
       RootTupleUserAndGteControlSuccessorFollowedByTupleSimplifier) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8], q: f32[8]) -> (f32[8], f32[8], f32[8]) {
  %p = f32[8] parameter(0)
  %q = f32[8] parameter(1)
  %copy = f32[8] copy(%p)
  %tup2 = (f32[8], f32[8]) tuple(%copy, %q)
  %reader = f32[8] exponential(%copy)
  %barrier = f32[8] opt-barrier(%copy), control-predecessors={%reader}
  %gte_succ = f32[8] get-tuple-element(%tup2), index=0, control-predecessors={%barrier}
  %after = f32[8] negate(%gte_succ)
  ROOT %out = (f32[8], f32[8], f32[8]) tuple(%barrier, %after, %reader)
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(module->schedule().Verify());
  ASSERT_OK_AND_ASSIGN(bool simplified, TupleSimplifier().Run(module.get()));
  EXPECT_TRUE(simplified);
  ASSERT_OK(module->schedule().Verify());

  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  const HloInstruction* reader = FindInstruction(module.get(), "reader");
  const HloInstruction* after = FindInstruction(module.get(), "after");
  const HloInstruction* out = FindInstruction(module.get(), "out");
  ASSERT_NE(copy, nullptr);
  ASSERT_NE(reader, nullptr);
  ASSERT_NE(after, nullptr);
  ASSERT_NE(out, nullptr);
  EXPECT_EQ(FindInstruction(module.get(), "gte_succ"), nullptr);
  EXPECT_EQ(FindInstruction(module.get(), "tup2"), nullptr);
  EXPECT_EQ(after->operand(0), copy);
  EXPECT_THAT(copy->control_predecessors(), IsEmpty());
  EXPECT_THAT(after->control_predecessors(),
              UnorderedElementsAre(copy, reader));
  EXPECT_THAT(out->control_predecessors(), ElementsAre(reader));
}

// Control successors attached to transparent GTE or tuple users still receive
// relayed control predecessors, while a dead non-root tuple does not.
TEST_F(OptimizationBarrierExpanderTest,
       TransparentGteAndTupleControlSuccessorsReceiveRelayedPredecessors) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8], q: f32[8]) -> (f32[8], f32[8], f32[8]) {
  %p = f32[8] parameter(0)
  %q = f32[8] parameter(1)
  %copy = f32[8] copy(%p)
  %reader = f32[8] exponential(%copy)
  %tup_in = (f32[8], f32[8]) tuple(%copy, %q)
  %barrier = (f32[8], f32[8]) opt-barrier(%tup_in), control-predecessors={%reader}
  %gte = f32[8] get-tuple-element(%barrier), index=0
  %after_gte = f32[8] negate(%q), control-predecessors={%gte}
  %mid_tup = (f32[8], f32[8]) tuple(%gte, %q)
  %after_tup = f32[8] abs(%q), control-predecessors={%mid_tup}
  %dead_tup = ((f32[8], f32[8]), f32[8]) tuple(%barrier, %q)
  ROOT %out = (f32[8], f32[8], f32[8]) tuple(%reader, %after_gte, %after_tup)
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(module->schedule().Verify());
  ASSERT_OK_AND_ASSIGN(bool simplified, TupleSimplifier().Run(module.get()));
  EXPECT_TRUE(simplified);
  ASSERT_OK(module->schedule().Verify());

  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  const HloInstruction* reader = FindInstruction(module.get(), "reader");
  const HloInstruction* after_gte = FindInstruction(module.get(), "after_gte");
  const HloInstruction* after_tup = FindInstruction(module.get(), "after_tup");
  const HloInstruction* dead_tup = FindInstruction(module.get(), "dead_tup");
  ASSERT_NE(copy, nullptr);
  ASSERT_NE(reader, nullptr);
  ASSERT_NE(after_gte, nullptr);
  ASSERT_NE(after_tup, nullptr);
  ASSERT_NE(dead_tup, nullptr);
  EXPECT_THAT(copy->control_predecessors(), IsEmpty());
  EXPECT_THAT(dead_tup->control_predecessors(), IsEmpty());
  EXPECT_THAT(after_gte->control_predecessors(), ::testing::Contains(reader));
  EXPECT_THAT(after_tup->control_predecessors(), ::testing::Contains(reader));
}

// A ROOT tuple that also has a dead GTE user still receives relayed control
// predecessors (it is not silently dropped when traversing its users).
TEST_F(OptimizationBarrierExpanderTest,
       RootTupleWithDeadGteUserStillReceivesControlPredecessor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8], q: f32[8]) -> (f32[8], f32[8]) {
  %p = f32[8] parameter(0)
  %q = f32[8] parameter(1)
  %copy = f32[8] copy(%p)
  %reader = f32[8] exponential(%copy)
  %barrier = f32[8] opt-barrier(%copy), control-predecessors={%reader}
  ROOT %out = (f32[8], f32[8]) tuple(%barrier, %q)
  %dead_gte = f32[8] get-tuple-element(%out), index=0
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(module->schedule().Verify());
  ASSERT_OK_AND_ASSIGN(bool simplified, TupleSimplifier().Run(module.get()));
  EXPECT_TRUE(simplified);
  ASSERT_OK(module->schedule().Verify());

  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  const HloInstruction* reader = FindInstruction(module.get(), "reader");
  const HloInstruction* out = FindInstruction(module.get(), "out");
  ASSERT_NE(copy, nullptr);
  ASSERT_NE(reader, nullptr);
  ASSERT_NE(out, nullptr);
  EXPECT_THAT(copy->control_predecessors(), IsEmpty());
  EXPECT_THAT(out->control_predecessors(), ElementsAre(reader));
}

// A ROOT get-tuple-element of a tuple barrier must not receive control
// predecessors directly; otherwise TupleSimplifier would move them backward
// onto %copy and create a cycle.
TEST_F(OptimizationBarrierExpanderTest,
       RootGteOfTupleBarrierFollowedByTupleSimplifierDoesNotCycle) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

ENTRY %main (p: f32[8], q: f32[8]) -> f32[8] {
  %p = f32[8] parameter(0)
  %q = f32[8] parameter(1)
  %copy = f32[8] copy(%p)
  %reader = f32[8] exponential(%copy)
  %tup = (f32[8], f32[8]) tuple(%copy, %q)
  %barrier = (f32[8], f32[8]) opt-barrier(%tup), control-predecessors={%reader}
  ROOT %gte = f32[8] get-tuple-element(%barrier), index=0
})"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierExpander().Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(module->schedule().Verify());
  ASSERT_OK_AND_ASSIGN(bool simplified, TupleSimplifier().Run(module.get()));
  EXPECT_TRUE(simplified);
  ASSERT_OK(module->schedule().Verify());

  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  ASSERT_NE(copy, nullptr);
  EXPECT_EQ(module->entry_computation()->root_instruction(), copy);
  EXPECT_THAT(copy->control_predecessors(), IsEmpty());
}

}  // namespace
}  // namespace xla
