# SPDX-License-Identifier: Apache-2.0

import random
import threading
import time
from types import SimpleNamespace

import pytest

from vllm_ascend.spec_decode.pearl.native_engine import (
    normalize_spec_rhythm_slo_class,
    order_spec_rhythm_admission_candidates,
    order_spec_rhythm_admission_params,
    spec_rhythm_active_class_counts,
    spec_rhythm_any_when_enabled,
    spec_rhythm_class_cap_blocks,
    spec_rhythm_class_caps_enabled,
    spec_rhythm_eager_class_floors,
    spec_rhythm_home_capacities,
    spec_rhythm_select_fixed_gamma_eager_budget,
    spec_rhythm_waiting_requests,
)
from vllm_ascend.spec_decode.pearl.runtime import PearlDualModelScheduler
from vllm_ascend.spec_decode.pearl.spec_rhythm import (
    PipelinePhase,
    ProposalLifecycle,
    SpecRhythmBudgetShaper,
    SpecRhythmPipelineController,
    SpecRhythmRuntimeState,
    SpecRhythmScheduler,
)


def _states(count=4):
    return {
        index: SpecRhythmRuntimeState(
            request_index=index,
            home_batch_id=index % 2,
            slo_tpot_ms=40.0 if index < 2 else 150.0,
        )
        for index in range(count)
    }


def _publish_ready(controller, indices, gamma=4):
    controller.publish([controller.new_ticket(index, gamma=gamma, eager=False) for index in indices])


@pytest.mark.parametrize("projected_wait_ms", [-1.0, 0.0, 87.5])
def test_paired_scheduling_metrics_match_standalone_definitions(projected_wait_ms):
    state = SpecRhythmRuntimeState(
        request_index=0,
        home_batch_id=0,
        slo_tpot_ms=40.0,
        delivered_tokens=65,
        decode_elapsed_ms=1987.5,
        arrival_wait_ms=320.0,
        arrival_debt_cap_tokens=4,
    )

    assert state.scheduling_metrics(projected_wait_ms) == (
        state.projected_progress_gap(projected_wait_ms),
        state.urgency(projected_wait_ms),
    )


def test_registered_unique_active_fast_path_preserves_execution_plan():
    states_checked = _states(64)
    states_trusted = _states(64)
    for states in (states_checked, states_trusted):
        for index, state in states.items():
            state.delivered_tokens = 65 + index % 8
            state.decode_elapsed_ms = 2400.0 + index
    checked = SpecRhythmPipelineController(states_checked)
    trusted = SpecRhythmPipelineController(states_trusted)
    for controller in (checked, trusted):
        _publish_ready(controller, range(64))

    kwargs = {
        "priority": True,
        "projected_wait_ms": 86.0,
        "merge_ready_homes": True,
        "max_target_requests": 32,
        "verification_budget": 128,
        "ready_candidate_counts": {index: 4 for index in range(64)},
    }
    checked_plan = checked.build_plan(range(64), **kwargs)
    trusted_plan = trusted.build_plan(
        tuple(range(64)),
        active_indices_registered_unique=True,
        **kwargs,
    )

    assert trusted_plan == checked_plan
    assert trusted_plan.target_scheduling_metrics == checked_plan.target_scheduling_metrics
    assert trusted_plan.target_scheduling_metrics == {
        index: states_trusted[index].scheduling_metrics(86.0)
        for index in trusted_plan.target_request_indices
    }
    assert trusted._ready_wait_cycles == checked._ready_wait_cycles


def test_loose_cap_only_reserves_for_visible_higher_priority_requests():
    params = [SimpleNamespace(arrival_ts=t) for t in (None, 3.0, 1.0, 4.0)]
    classes = ["loose", "tight", "tight", "normal"]
    pending = (0, 1, 2, 3)
    staged = {2}
    for now, expected, blocked in ((2.0, (0,), False), (3.0, (0, 1), True), (None, (0, 1, 3), True)):
        waiting = spec_rhythm_waiting_requests(pending, staged, params, now=now)
        assert waiting == expected
        decision = spec_rhythm_class_cap_blocks(
            "loose",
            active_counts={"loose": 3},
            pending_classes=[classes[i] for i in waiting],
            class_caps={"loose": 3},
        )
        assert decision is blocked


def test_slo_aware_admission_orders_strict_ready_requests_first():
    indices = (0, 1, 2, 3, 4)
    slo = {0: 150.0, 1: 40.0, 2: 50.0, 3: 40.0, 4: None}
    arrival = {0: 1.0, 1: 3.0, 2: 2.0, 3: 2.0, 4: 0.0}

    assert order_spec_rhythm_admission_candidates(
        indices,
        slo_tpot_ms=slo,
        arrival_ts=arrival,
        enabled=True,
    ) == (3, 1, 2, 0, 4)
    assert (
        order_spec_rhythm_admission_candidates(
            indices,
            slo_tpot_ms=slo,
            arrival_ts=arrival,
            enabled=False,
        )
        == indices
    )


def test_admission_param_fast_path_does_not_read_metadata_when_disabled():
    class UnreadableParams:
        @property
        def slo_tpot_ms(self):
            raise AssertionError("disabled admission must not read TPOT metadata")

        @property
        def arrival_ts(self):
            raise AssertionError("disabled admission must not read arrival metadata")

    assert order_spec_rhythm_admission_params(
        (2, 0, 1),
        request_params=[UnreadableParams(), UnreadableParams(), UnreadableParams()],
        enabled=False,
    ) == (2, 0, 1)


def test_admission_param_enabled_path_matches_slo_aware_ordering():
    params = [
        SimpleNamespace(slo_tpot_ms=150.0, arrival_ts=1.0),
        SimpleNamespace(slo_tpot_ms=40.0, arrival_ts=3.0),
        SimpleNamespace(slo_tpot_ms=50.0, arrival_ts=2.0),
        SimpleNamespace(slo_tpot_ms=40.0, arrival_ts=2.0),
        SimpleNamespace(slo_tpot_ms=None, arrival_ts=0.0),
    ]
    assert order_spec_rhythm_admission_params(
        (0, 1, 2, 3, 4),
        request_params=params,
        enabled=True,
    ) == (3, 1, 2, 0, 4)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "unclassified"),
        ("", "unclassified"),
        (" TIGHT ", "tight"),
        ("Normal", "normal"),
        ("LOOSE", "loose"),
        ("unknown", "unclassified"),
    ],
)
def test_normalize_spec_rhythm_slo_class(raw, expected):
    assert normalize_spec_rhythm_slo_class(raw) == expected


def test_scheduler_scan_gate_does_not_consume_disabled_conditions():
    def explode():
        raise AssertionError("disabled scheduler policy consumed its scan")
        yield True

    # These are the two zero-cost boundaries used for an empty suspended set
    # and a zero tight-target burst respectively.
    assert not spec_rhythm_any_when_enabled(False, explode())
    assert not spec_rhythm_any_when_enabled(False, explode())
    assert spec_rhythm_any_when_enabled(True, (False, True))


def test_active_class_count_fast_path_skips_disabled_scan():
    def explode():
        raise AssertionError("disabled class caps consumed active rows")
        yield 0

    assert (
        spec_rhythm_active_class_counts(
            explode(),
            enabled=False,
            class_of=lambda index: str(index),
        )
        is None
    )
    assert spec_rhythm_active_class_counts(
        (0, 1, 2, 3),
        enabled=True,
        class_of=lambda index: ("tight", "normal", "normal", "unclassified")[index],
    ) == {"tight": 1, "normal": 2, "loose": 0, "unclassified": 1}


def test_relaxed_active_cap_preserves_slots_only_while_tighter_work_is_pending():
    counts = {"tight": 40, "normal": 12, "loose": 4}
    caps = {"normal": 16, "loose": 4}

    assert spec_rhythm_class_cap_blocks(
        "loose",
        active_counts=counts,
        pending_classes=("loose", "tight"),
        class_caps=caps,
    )
    assert not spec_rhythm_class_cap_blocks(
        "loose",
        active_counts=counts,
        pending_classes=("loose",),
        class_caps=caps,
    )
    assert not spec_rhythm_class_cap_blocks(
        "normal",
        active_counts=counts,
        pending_classes=("tight",),
        class_caps=caps,
    )
    assert not spec_rhythm_class_caps_enabled({"normal": 0, "loose": 0})
    assert not spec_rhythm_class_caps_enabled({"normal": -1, "loose": 0})
    assert spec_rhythm_class_caps_enabled({"normal": 1, "loose": 0})
    assert not spec_rhythm_class_cap_blocks(
        "loose",
        active_counts=counts,
        pending_classes=("tight",),
        class_caps={"normal": 0, "loose": 0},
    )


def test_eager_class_floor_bias_preserves_default_and_prioritizes_tight():
    assert spec_rhythm_eager_class_floors(0.4, 0.0) == {
        "tight": 0.4,
        "normal": 0.4,
        "loose": 0.4,
        "unclassified": 0.4,
    }
    shifted = spec_rhythm_eager_class_floors(0.4, 0.05)
    assert shifted["tight"] == pytest.approx(0.35)
    assert shifted["normal"] == 0.4
    assert shifted["loose"] == pytest.approx(0.45)
    assert shifted["unclassified"] == 0.4
    assert spec_rhythm_eager_class_floors(0.1, 0.4)["tight"] == 0.0
    assert spec_rhythm_eager_class_floors(0.9, 0.4)["loose"] == 1.0
    for invalid in (-0.1, 0.5, float("nan")):
        with pytest.raises(ValueError, match="bias"):
            spec_rhythm_eager_class_floors(0.4, invalid)


def test_fixed_gamma_budget_keeps_complete_tight_proposals_first():
    states = _states(4)
    for state in states.values():
        state.delivered_tokens = 1
        state.decode_elapsed_ms = 1000.0
    selected = spec_rhythm_select_fixed_gamma_eager_budget(
        [2, 0, 3, 1],
        normal_count=1,
        gamma=4,
        verification_roof=12,
        states=states,
        projected_wait_ms=100.0,
        slo_classes=["tight", "tight", "loose", "loose"],
    )
    assert selected == (0, 1)
    with pytest.raises(ValueError, match="cover the normal"):
        spec_rhythm_select_fixed_gamma_eager_budget(
            [0],
            normal_count=4,
            gamma=4,
            verification_roof=12,
            states=states,
            projected_wait_ms=100.0,
            slo_classes=["tight"] * 4,
        )


def test_spec_rhythm_home_capacities_support_asymmetric_dual_batches():
    assert spec_rhythm_home_capacities(64, 0.5) == (32, 32)
    assert spec_rhythm_home_capacities(64, 0.625) == (40, 24)
    assert spec_rhythm_home_capacities(1, 0.625) == (1, 0)
    with pytest.raises(ValueError, match="fraction"):
        spec_rhythm_home_capacities(64, 1.0)


def test_single_batch_serial_plan_never_submits_draft_with_target():
    controller = SpecRhythmPipelineController(_states())
    warmup = controller.build_single_batch_plan(range(4), overlap=False)
    assert warmup.normal_draft_request_indices == (0, 1, 2, 3)
    assert warmup.target_request_indices == ()

    _publish_ready(controller, (0, 1))
    steady = controller.build_single_batch_plan(
        range(4),
        overlap=False,
        max_target_requests=2,
        verification_budget=8,
        ready_candidate_counts={0: 4, 1: 4},
    )
    assert steady.target_request_indices == (0, 1)
    assert steady.normal_draft_request_indices == ()
    assert steady.eager_candidate_indices == ()
    assert steady.target_home_batch_id is None


def test_single_batch_nano_pearl_plan_overlaps_same_batch_ahead_of_turn():
    controller = SpecRhythmPipelineController(_states())
    _publish_ready(controller, (0, 1))
    steady = controller.build_single_batch_plan(
        range(4),
        overlap=True,
        max_target_requests=2,
        verification_budget=8,
        ready_candidate_counts={0: 4, 1: 4},
    )
    assert steady.target_request_indices == (0, 1)
    assert steady.normal_draft_request_indices == (2, 3)
    assert steady.eager_candidate_indices == (0, 1)
    assert steady.target_home_batch_id is None
    assert steady.draft_home_batch_id == 0


def test_single_batch_plan_defers_whole_proposals_under_target_cap():
    controller = SpecRhythmPipelineController(_states())
    _publish_ready(controller, range(4))
    first = controller.build_single_batch_plan(
        range(4),
        overlap=False,
        max_target_requests=2,
        verification_budget=8,
        ready_candidate_counts={index: 4 for index in range(4)},
    )
    assert first.target_request_indices == (0, 1)
    assert first.deferred_target_request_indices == (2, 3)
    assert sum(first.target_candidate_budgets.values()) == 8


def test_progress_gap_matches_paper_equation():
    state = SpecRhythmRuntimeState(
        request_index=0,
        home_batch_id=0,
        slo_tpot_ms=40.0,
        delivered_tokens=4,
        decode_elapsed_ms=150.0,
    )
    assert state.projected_progress_gap(90.0) == 2
    assert state.projected_progress_gap(0.0) == 0


def test_arrival_wait_is_scheduler_debt_but_not_decode_tpot():
    state = SpecRhythmRuntimeState(
        request_index=0,
        home_batch_id=0,
        slo_tpot_ms=40.0,
        arrival_wait_ms=120.0,
        delivered_tokens=4,
        decode_elapsed_ms=80.0,
    )
    assert state.effective_elapsed_ms == 200.0
    assert state.observed_tpot_ms == 20.0
    assert state.projected_progress_gap(0.0) == 1


def test_arrival_wait_scheduler_debt_can_be_bounded_by_slo_intervals():
    state = SpecRhythmRuntimeState(
        request_index=0,
        home_batch_id=0,
        slo_tpot_ms=40.0,
        arrival_wait_ms=1000.0,
        arrival_debt_cap_tokens=4,
        delivered_tokens=4,
        decode_elapsed_ms=80.0,
    )
    assert state.effective_elapsed_ms == 240.0
    assert state.observed_tpot_ms == 20.0
    assert state.projected_progress_gap(0.0) == 2


def test_terminal_slack_uses_final_decode_budget_not_arrival_wait():
    state = SpecRhythmRuntimeState(
        request_index=0,
        home_batch_id=0,
        slo_tpot_ms=40.0,
        output_token_budget=10,
        arrival_wait_ms=500.0,
        decode_elapsed_ms=310.0,
    )

    assert state.terminal_slack_ms(20.0) == 70.0


def test_budget_shaper_honors_batch_roof_and_draft_window():
    states = _states()
    states[0].decode_elapsed_ms = 300.0
    states[1].decode_elapsed_ms = 300.0
    shaper = SpecRhythmBudgetShaper(
        min_gamma=1,
        max_gamma=5,
        roofline={"batch:2": 7},
    )
    plan = shaper.shape(
        plan_id=3,
        normal_request_indices=[1, 3],
        eager_request_indices=[0, 2],
        states=states,
        projected_wait_ms=80.0,
        context_len=256,
        draft_token_budget=9,
    )
    assert sum(plan.normal_budgets.values()) <= 7
    assert sum(plan.eager_budgets.values()) <= 7
    assert plan.allocated_draft_tokens <= 9
    assert plan.eager_priorities[0] > plan.eager_priorities[2]
    assert plan.eager_budgets.get(0, 0) >= plan.eager_budgets.get(2, 0)


def test_fixed_verification_budget_is_independent_of_gamma():
    states = _states(4)
    shaper_gamma2 = SpecRhythmBudgetShaper(
        min_gamma=1,
        max_gamma=2,
        verification_budget=12,
    )
    shaper_gamma5 = SpecRhythmBudgetShaper(
        min_gamma=1,
        max_gamma=5,
        verification_budget=12,
    )
    assert shaper_gamma2.verification_roof(64, 2048) == 12
    assert shaper_gamma5.verification_roof(64, 2048) == 12
    plan = shaper_gamma5.shape(
        plan_id=0,
        normal_request_indices=[1, 3],
        eager_request_indices=[0, 2],
        states=states,
        projected_wait_ms=0.0,
        context_len=2048,
        batch_size=64,
    )
    assert plan.verification_roof == 12
    # B is an independent upper bound, not a mandate to start gap-zero eager
    # work. The two normal requests reach their caps; two slots remain unused.
    assert plan.allocated_draft_tokens == 10
    assert plan.verification_input_tokens == 12  # Legacy envelope-size alias, not actual packed input.
    assert plan.unused_verification_tokens == 2
    assert plan.eager_budgets == {}


def test_measured_zero_roof_defers_speculation_without_inventing_gamma_budget():
    from vllm_ascend.spec_decode.pearl.roofline import ProfiledRoofline

    roofline = ProfiledRoofline(
        {"2:1": 0},
        {
            "attention_backend": "fused_infer_attention_tree_v1",
            "ar_attention_backend": "paged_attention_v1",
        },
        (),
    )
    shaper = SpecRhythmBudgetShaper(min_gamma=1, max_gamma=4, roofline=roofline)
    states = {index: SpecRhythmRuntimeState(request_index=index, home_batch_id=index) for index in range(2)}
    plan = shaper.shape(
        plan_id=3,
        normal_request_indices=[0, 1],
        eager_request_indices=[],
        states=states,
        projected_wait_ms=10.0,
        context_len=128,
        batch_size=2,
    )
    assert plan.verification_roof == 0
    assert plan.normal_budgets == {}
    assert plan.deferred_normal_request_indices == (0, 1)


def test_execution_plan_roof_is_reused_without_a_second_lookup():
    states = _states(2)
    shaper = SpecRhythmBudgetShaper(
        min_gamma=1,
        max_gamma=8,
        roofline={"2:1": 7, "batch:1": 1},
    )
    plan = shaper.shape(
        plan_id=4,
        normal_request_indices=[0],
        eager_request_indices=[],
        states=states,
        projected_wait_ms=0.0,
        context_len=32,
        # The execution controller has already looked up B for the complete
        # active state.  A one-row drafting window must not re-key the table.
        batch_size=1,
        verification_roof=7,
    )
    assert plan.verification_roof == 7
    assert plan.normal_budgets == {0: 7}


def test_execution_plan_roof_must_be_non_negative():
    states = _states(1)
    shaper = SpecRhythmBudgetShaper(min_gamma=1, max_gamma=8)
    with pytest.raises(ValueError, match="execution-plan verification roof"):
        shaper.shape(
            plan_id=0,
            normal_request_indices=[0],
            eager_request_indices=[],
            states=states,
            projected_wait_ms=0.0,
            context_len=32,
            verification_roof=-1,
        )


def test_fixed_budget_does_not_bypass_low_acceptance_eager_gate():
    states = _states(2)
    states[0].acceptance_ema = 0.01
    states[0].decode_elapsed_ms = 1000.0
    shaper = SpecRhythmBudgetShaper(
        min_gamma=1,
        max_gamma=8,
        verification_budget=8,
    )
    plan = shaper.shape(
        plan_id=0,
        normal_request_indices=[],
        eager_request_indices=[0],
        states=states,
        projected_wait_ms=100.0,
        context_len=32,
    )
    assert plan.eager_budgets == {}
    assert plan.allocated_draft_tokens == 0
    assert plan.unused_verification_tokens == 8


def test_zero_benefit_normal_keeps_minimum_but_does_not_fill_fixed_budget():
    states = _states(1)
    states[0].acceptance_ema = 0.0
    shaper = SpecRhythmBudgetShaper(
        min_gamma=1,
        max_gamma=8,
        verification_budget=8,
    )
    plan = shaper.shape(
        plan_id=0,
        normal_request_indices=[0],
        eager_request_indices=[],
        states=states,
        projected_wait_ms=100.0,
        context_len=32,
    )
    assert plan.normal_budgets == {0: 1}
    assert plan.unused_verification_tokens == 7


def test_small_fixed_budget_defers_normal_rows_without_starvation():
    states = _states(4)
    states[0].decode_elapsed_ms = 1e6
    shaper = SpecRhythmBudgetShaper(
        min_gamma=1,
        max_gamma=8,
        verification_budget=1,
    )
    selected = []
    for plan_id in range(4):
        plan = shaper.shape(
            plan_id=plan_id,
            normal_request_indices=list(states),
            eager_request_indices=[],
            states=states,
            projected_wait_ms=100.0,
            context_len=32,
        )
        assert sum(plan.normal_budgets.values()) == 1
        assert len(plan.deferred_normal_request_indices) == 3
        selected.extend(plan.normal_budgets)
    assert set(selected) == set(states)


def test_normal_deferral_age_survives_opposite_home_draft_window():
    states = _states(3)
    states[0].decode_elapsed_ms = 1e6
    shaper = SpecRhythmBudgetShaper(
        min_gamma=1,
        max_gamma=8,
        verification_budget=1,
    )

    def shape(indices, plan_id):
        return shaper.shape(
            plan_id=plan_id,
            normal_request_indices=indices,
            eager_request_indices=[],
            states=states,
            projected_wait_ms=100.0,
            context_len=32,
        )

    assert shape([0, 2], 0).normal_budgets == {0: 1}
    assert shape([1], 1).normal_budgets == {1: 1}
    assert shape([0, 2], 2).normal_budgets == {2: 1}


def test_zero_draft_window_defers_normal_rows_without_failure():
    states = _states(2)
    shaper = SpecRhythmBudgetShaper(
        min_gamma=1,
        max_gamma=8,
        verification_budget=8,
    )
    plan = shaper.shape(
        plan_id=0,
        normal_request_indices=[0, 1],
        eager_request_indices=[],
        states=states,
        projected_wait_ms=100.0,
        context_len=32,
        draft_token_budget=0,
    )
    assert plan.normal_budgets == {}
    assert plan.deferred_normal_request_indices == (0, 1)


def test_budget_shaper_preserves_prefix_by_allocating_integer_depths():
    states = _states(2)
    states[0].decode_elapsed_ms = 500.0
    shaper = SpecRhythmBudgetShaper(min_gamma=1, max_gamma=4)
    plan = shaper.shape(
        plan_id=0,
        normal_request_indices=[1],
        eager_request_indices=[0],
        states=states,
        projected_wait_ms=100.0,
        context_len=32,
        draft_token_budget=5,
    )
    assert 1 <= plan.normal_budgets[1] <= 4
    assert 1 <= plan.eager_budgets[0] <= 4
    assert plan.allocated_draft_tokens == 5


def test_fixed_gamma_reserves_complete_eager_proposals_inside_global_b():
    states = {
        index: SpecRhythmRuntimeState(
            request_index=index,
            home_batch_id=index % 2,
            slo_tpot_ms=40.0,
            delivered_tokens=1,
            decode_elapsed_ms=1000.0,
        )
        for index in range(40)
    }
    shaper = SpecRhythmBudgetShaper(
        min_gamma=4,
        max_gamma=4,
        verification_budget=120,
    )

    plan = shaper.shape(
        plan_id=0,
        normal_request_indices=range(30),
        eager_request_indices=range(30, 40),
        states=states,
        projected_wait_ms=100.0,
        context_len=32,
        eager_reserve_tokens=24,
    )

    assert plan.eager_budgets == {index: 4 for index in range(30, 36)}
    assert len(plan.normal_budgets) == 24
    assert set(plan.normal_budgets.values()) == {4}
    assert len(plan.deferred_normal_request_indices) == 6
    assert sum(plan.normal_budgets.values()) + sum(plan.eager_budgets.values()) == 120


def test_eager_reserve_does_not_withhold_b_without_eligible_eager_work():
    states = {
        index: SpecRhythmRuntimeState(
            request_index=index,
            home_batch_id=index % 2,
            slo_tpot_ms=40.0,
            delivered_tokens=1,
            decode_elapsed_ms=1000.0,
            acceptance_ema=(1.0 if index < 30 else 0.0),
        )
        for index in range(40)
    }
    shaper = SpecRhythmBudgetShaper(
        min_gamma=4,
        max_gamma=4,
        verification_budget=120,
    )

    plan = shaper.shape(
        plan_id=0,
        normal_request_indices=range(30),
        eager_request_indices=range(30, 40),
        states=states,
        projected_wait_ms=100.0,
        context_len=32,
        eager_reserve_tokens=24,
    )

    assert plan.eager_budgets == {}
    assert plan.normal_budgets == {index: 4 for index in range(30)}
    assert plan.deferred_normal_request_indices == ()
    assert plan.allocated_draft_tokens == 120


def test_budget_shaper_uses_class_floor_for_fixed_graph_eager_work():
    states = {
        0: SpecRhythmRuntimeState(
            request_index=0,
            home_batch_id=0,
            slo_tpot_ms=40.0,
            delivered_tokens=1,
            decode_elapsed_ms=1000.0,
            acceptance_ema=0.35,
        )
    }
    shaper = SpecRhythmBudgetShaper(
        min_gamma=4,
        max_gamma=4,
        verification_budget=4,
        acceptance_floor=0.4,
    )

    def shape(floors=None):
        return shaper.shape(
            plan_id=0,
            normal_request_indices=[],
            eager_request_indices=[0],
            states=states,
            projected_wait_ms=100.0,
            context_len=32,
            acceptance_floors=floors,
        )

    assert shape().eager_budgets == {}
    assert shape({0: 0.3}).eager_budgets == {0: 4}
    with pytest.raises(ValueError, match="acceptance floors"):
        shape({0: float("nan")})


def test_budget_plan_rejects_normal_plus_eager_global_roof_overrun():
    from vllm_ascend.spec_decode.pearl.spec_rhythm import SpecRhythmBudgetPlan

    with pytest.raises(ValueError, match="global target verification roofline"):
        SpecRhythmBudgetPlan(
            plan_id=0,
            normal_budgets={0: 3},
            eager_budgets={1: 3},
            progress_gaps={0: 0, 1: 0},
            eager_priorities={1: 0.0},
            verification_roof=5,
            draft_token_budget=6,
            allocated_draft_tokens=6,
        )


def test_dual_batch_pipeline_warms_up_then_alternates():
    states = _states()
    controller = SpecRhythmPipelineController(states)
    warmup = controller.build_plan([0, 1, 2, 3])
    assert warmup.phase is PipelinePhase.WARMUP
    assert warmup.target_request_indices == ()
    assert warmup.normal_draft_request_indices == (0, 2)

    tickets = [controller.new_ticket(index, gamma=4, eager=False) for index in (0, 2)]
    controller.publish(tickets)
    first = controller.build_plan([0, 1, 2, 3])
    assert first.phase is PipelinePhase.STEADY
    assert first.target_request_indices == (0, 2)
    assert first.normal_draft_request_indices == (1, 3)
    assert first.eager_candidate_indices == (0, 2)


def test_slo_pipeline_can_merge_ready_home_batches():
    states = _states()
    controller = SpecRhythmPipelineController(states)
    tickets = [controller.new_ticket(index, gamma=4, eager=False) for index in (0, 2)]
    controller.publish(tickets)
    # Publish the opposite home so both logical batches are ready at once.
    opposite = [controller.new_ticket(index, gamma=4, eager=False) for index in (1, 3)]
    controller.publish(opposite)
    merged = controller.build_plan([0, 1, 2, 3], merge_ready_homes=True)
    assert set(merged.target_request_indices) == {0, 1, 2, 3}


def test_target_replay_reservation_defers_promoted_eager_rows():
    states = _states()
    controller = SpecRhythmPipelineController(states)
    controller.publish([controller.new_ticket(index, gamma=4, eager=False) for index in (0, 2)])
    promoted = {index: controller.new_ticket(index, gamma=4, eager=True) for index in (0, 2)}
    controller.publish(list(promoted.values()))
    for index in (0, 2):
        assert _finish_simulated_proposal(controller, index) is promoted[index]
    controller.publish([controller.new_ticket(index, gamma=4, eager=False) for index in (1, 3)])

    plan = controller.build_plan(
        [0, 1, 2, 3],
        merge_ready_homes=True,
        max_target_requests=2,
        verification_budget=8,
        reserved_target_request_indices=(1, 2),
        reserved_target_home_batch_id=1,
    )

    assert plan.target_home_batch_id == 1
    assert plan.target_request_indices == (1, 2)
    assert plan.deferred_target_request_indices == (0, 3)
    assert plan.target_candidate_budgets == {1: 4, 2: 4}


@pytest.mark.parametrize(
    ("reserved", "home", "match"),
    [
        ((1, 3), None, "both rows and a home"),
        ((3, 1), 1, "active-row order"),
        ((1, 3), 1, "row limit"),
    ],
)
def test_target_replay_reservation_fails_closed(reserved, home, match):
    controller = SpecRhythmPipelineController(_states())
    _publish_ready(controller, (0, 1, 2, 3))
    kwargs = {
        "reserved_target_request_indices": reserved,
        "reserved_target_home_batch_id": home,
        "max_target_requests": 1 if match == "row limit" else 2,
    }
    with pytest.raises(ValueError, match=match):
        controller.build_plan([0, 1, 2, 3], **kwargs)


def test_target_replay_reservation_rejects_stale_row_route():
    controller = SpecRhythmPipelineController(_states())
    _publish_ready(controller, (1, 3))
    controller.request_states[1].home_batch_id = 0

    with pytest.raises(ValueError, match="stale or misrouted"):
        controller.build_plan(
            [0, 1, 2, 3],
            reserved_target_request_indices=(1, 3),
            reserved_target_home_batch_id=1,
        )


def test_slo_pipeline_keeps_alternating_home_by_default():
    states = _states()
    controller = SpecRhythmPipelineController(states)
    controller.publish([controller.new_ticket(index, gamma=4, eager=False) for index in (0, 2)])
    controller.publish([controller.new_ticket(index, gamma=4, eager=False) for index in (1, 3)])

    plan = controller.build_plan([0, 1, 2, 3])

    assert plan.target_request_indices == (0, 2)
    assert plan.normal_draft_request_indices == ()
    assert plan.eager_candidate_indices == (0, 2)


def test_promoted_eager_joins_next_opposite_home_without_merging_old_ready_rows():
    states = _states(3)
    controller = SpecRhythmPipelineController(states)

    # Promote request 2's ahead-of-turn proposal from home 0.
    controller.publish([controller.new_ticket(2, gamma=4, eager=False)])
    promoted = controller.new_ticket(2, gamma=4, eager=True)
    controller.publish([promoted])
    assert _finish_simulated_proposal(controller, 2) is promoted

    # Home 1 owns the next normal verification. Home 0 also has an older
    # normal ticket, which must not be swept in with the promoted continuation.
    controller.publish(
        [
            controller.new_ticket(0, gamma=4, eager=False),
            controller.new_ticket(1, gamma=4, eager=False),
        ]
    )
    plan = controller.build_plan(
        [0, 1, 2],
        verification_budget=8,
    )

    assert plan.target_home_batch_id == 1
    assert plan.target_request_indices == (1, 2)
    assert plan.target_candidate_budgets == {1: 4, 2: 4}
    assert 0 not in plan.target_request_indices

    # Per-request completion order is mixed-home; the cycle owner controls
    # the next normal home after all tickets have committed.
    for index in plan.target_request_indices:
        _finish_simulated_proposal(controller, index)
    controller.finish_cycle(plan.target_home_batch_id)
    assert controller.next_target_home_batch_id == 0


def _finish_simulated_proposal(controller, index, *, fully_accepted=True):
    proposed = controller.ready[index].gamma
    accepted = proposed if fully_accepted else proposed // 2
    return controller.finish_verification(
        index,
        fully_accepted=fully_accepted,
        proposed_tokens=proposed,
        accepted_tokens=accepted,
        delivered_tokens=accepted + 1,
        draft_confidence=1.0,
        ema_alpha=0.2,
    )


def test_actual_ready_budget_bounds_retained_eager_plus_new_normal():
    """Audit regression: independently legal 4 + 8 proposals must not verify as 12."""
    controller = SpecRhythmPipelineController(_states(), next_target_home_batch_id=1)
    controller.publish(
        [
            controller.new_ticket(1, gamma=3, eager=False),
            controller.new_ticket(3, gamma=5, eager=False),
        ]
    )
    first = controller.build_plan(range(4), verification_budget=8)
    assert first.target_candidate_budgets == {1: 3, 3: 5}
    retained = controller.new_ticket(1, gamma=4, eager=True)
    controller.publish(
        [
            retained,
            controller.new_ticket(0, gamma=3, eager=False),
            controller.new_ticket(2, gamma=1, eager=False),
        ]
    )
    assert _finish_simulated_proposal(controller, 1) is retained
    _finish_simulated_proposal(controller, 3, fully_accepted=False)
    second = controller.build_plan(range(4), verification_budget=8)
    # The promoted request joins the next opposite-home target batch instead
    # of lingering for a full additional rotation.
    assert second.target_candidate_budgets == {0: 3, 1: 4, 2: 1}
    assert second.normal_draft_request_indices == (3,)
    fresh = controller.new_ticket(3, gamma=8, eager=False)
    controller.publish([fresh])
    for index in second.target_request_indices:
        _finish_simulated_proposal(controller, index, fully_accepted=False)

    third = controller.build_plan(range(4), verification_budget=8)
    assert sum(third.target_candidate_budgets.values()) <= 8
    assert third.target_request_indices == (3,)
    assert third.target_candidate_budgets == {3: 8}
    assert controller.ready[3] is fresh
    assert fresh.lifecycle is ProposalLifecycle.AVAILABLE
    assert fresh.gamma == 8  # No unsafe truncation of the tree or dependency.


@pytest.mark.parametrize("merge_homes", [False, True])
@pytest.mark.parametrize("priority", [False, True])
def test_actual_ready_budget_holds_under_rolling_continuations(merge_homes, priority):
    random_source = random.Random(0)
    states = _states()
    controller = SpecRhythmPipelineController(states)
    shaper = SpecRhythmBudgetShaper(
        min_gamma=1,
        max_gamma=8,
        verification_budget=8,
    )
    completed_rounds = {index: 0 for index in states}
    promoted_count = 0
    for _ in range(120):
        for state in states.values():
            state.add_decode_time(50.0)
        execution = controller.build_plan(
            tuple(states),
            priority=priority,
            projected_wait_ms=100.0,
            merge_ready_homes=merge_homes,
            verification_budget=8,
        )
        assert sum(execution.target_candidate_budgets.values()) <= 8
        assert execution.target_candidate_budgets == {
            index: controller.ready[index].gamma for index in execution.target_request_indices
        }
        budget = shaper.shape(
            plan_id=execution.plan_id,
            normal_request_indices=execution.normal_draft_request_indices,
            eager_request_indices=execution.eager_candidate_indices,
            states=states,
            projected_wait_ms=100.0,
            context_len=32,
        )
        assert budget.allocated_draft_tokens <= 8
        controller.publish(
            [
                controller.new_ticket(index, gamma=gamma, eager=eager)
                for budgets, eager in ((budget.normal_budgets, False), (budget.eager_budgets, True))
                for index, gamma in budgets.items()
            ]
        )
        for index in execution.target_request_indices:
            promoted = _finish_simulated_proposal(
                controller,
                index,
                fully_accepted=random_source.random() < 0.7,
            )
            promoted_count += int(promoted is not None)
            completed_rounds[index] += 1
    assert promoted_count > 0
    assert min(completed_rounds.values()) > 5


@pytest.mark.parametrize("request_cap", [None, 1])
def test_budget_deferral_does_not_starve_large_relaxed_request(request_cap):
    states = _states(2)
    states[0].decode_elapsed_ms = 1e6
    states[1].slo_tpot_ms = 150.0
    states[1].home_batch_id = 0
    controller = SpecRhythmPipelineController(states)
    controller.publish(
        [
            controller.new_ticket(0, gamma=1, eager=False),
            controller.new_ticket(1, gamma=8, eager=False),
        ]
    )
    first = controller.build_plan(
        [0, 1],
        verification_budget=8,
        max_target_requests=request_cap,
    )
    assert first.target_request_indices == (0,)
    _finish_simulated_proposal(controller, 0)
    controller.publish([controller.new_ticket(0, gamma=1, eager=False)])
    second = controller.build_plan(
        [0, 1],
        verification_budget=8,
        max_target_requests=request_cap,
    )
    assert second.target_candidate_budgets == {1: 8}


def test_slo_ready_budget_prioritizes_a_need_before_deferral_age():
    states = _states(2)
    for state in states.values():
        state.home_batch_id = 0
        state.delivered_tokens = 1
        state.decode_elapsed_ms = 200.0
    states[0].slo_tpot_ms = 40.0
    states[1].slo_tpot_ms = 150.0
    controller = SpecRhythmPipelineController(states)
    controller.publish([controller.new_ticket(index, gamma=4, eager=False) for index in states])
    # Even a previously deferred relaxed request cannot displace the tight
    # request while the latter has the larger section-4.3 progress gap.
    controller._ready_wait_cycles[1] = 10

    plan = controller.build_plan(
        [0, 1],
        priority=True,
        projected_wait_ms=100.0,
        merge_ready_homes=True,
        verification_budget=4,
    )

    assert plan.target_request_indices == (0,)
    assert plan.deferred_target_request_indices == (1,)


def test_drain_lrtf_selects_complete_windows_with_largest_remaining_service():
    states = {
        index: SpecRhythmRuntimeState(
            request_index=index,
            home_batch_id=0,
            slo_tpot_ms=40.0,
            output_token_budget=256,
            delivered_tokens=33 if index < 32 else 129,
            verification_rounds=16,
        )
        for index in range(64)
    }
    controller = SpecRhythmPipelineController(states)
    controller.publish([controller.new_ticket(index, gamma=4, eager=False) for index in states])
    # Make every shorter request much older. Remaining service must remain the
    # primary drain key, with age used only to break equivalent estimates.
    controller._ready_wait_cycles.update({index: 100 for index in range(32, 64)})

    plan = controller.build_plan(
        states,
        remaining_service_first=True,
        merge_ready_homes=True,
        max_target_requests=32,
        verification_budget=128,
    )

    assert plan.target_request_indices == tuple(range(32))
    assert plan.deferred_target_request_indices == tuple(range(32, 64))
    assert plan.target_candidate_budgets == {index: 4 for index in range(32)}
    assert sum(plan.target_candidate_budgets.values()) == 128


def test_drain_lrtf_unifies_ready_and_repair_ranking_without_changing_row_count():
    states = {
        index: SpecRhythmRuntimeState(
            request_index=index,
            home_batch_id=index % 2,
            slo_tpot_ms=40.0,
            output_token_budget=256,
            delivered_tokens=(33 if index in (0, 2) else 225 if index in (4, 7) else 1 if index == 6 else 65),
            verification_rounds=1 if index == 6 else 16,
        )
        for index in range(8)
    }
    controller = SpecRhythmPipelineController(states)
    _publish_ready(controller, (0, 2, 4))
    # Age is a tie-break only.  Neither the almost-complete ready row 4 nor
    # the almost-complete repair row 7 may displace a longer remaining job.
    controller._ready_wait_cycles[4] = 100
    controller._draft_wait_cycles[7] = 100

    plan = controller.build_plan(
        states,
        remaining_service_first=True,
        merge_ready_homes=True,
        max_target_requests=2,
        verification_budget=8,
    )

    assert plan.target_request_indices == (0, 2)
    assert plan.deferred_target_request_indices == (4,)
    # The legacy opposite-home lane contains exactly four rows.  Unified
    # drain-LRTF may replace one with the longer home-0 repair (row 6), but it
    # cannot grow the physical draft batch or alter fixed gamma/B.
    assert len(plan.normal_draft_request_indices) == 4
    assert set(plan.normal_draft_request_indices) == {1, 3, 5, 6}
    assert 7 not in plan.normal_draft_request_indices
    assert plan.target_candidate_budgets == {0: 4, 2: 4}
    assert sum(plan.target_candidate_budgets.values()) == 8
    assert plan.remaining_service_target_ranked
    assert plan.remaining_service_normal_ranked
    assert plan.remaining_service_target_candidates == 3
    assert plan.remaining_service_normal_candidates == 5
    assert plan.remaining_service_normal_selected == 4
    assert plan.remaining_service_normal_cross_home_selected == 1


def test_drain_target_lrtf_preserves_the_legacy_draft_home_rotation():
    states = {
        index: SpecRhythmRuntimeState(
            request_index=index,
            home_batch_id=index % 2,
            output_token_budget=256,
            delivered_tokens=(33 if index in (0, 2, 6) else 225 if index in (4, 7) else 65),
            verification_rounds=16,
        )
        for index in range(8)
    }
    controller = SpecRhythmPipelineController(states)
    _publish_ready(controller, (0, 2, 4))

    plan = controller.build_plan(
        states,
        remaining_service_target_first=True,
        merge_ready_homes=True,
        max_target_requests=2,
        verification_budget=8,
    )

    assert plan.target_request_indices == (0, 2)
    assert plan.deferred_target_request_indices == (4,)
    assert plan.normal_draft_request_indices == (1, 3, 5, 7)
    assert plan.remaining_service_target_ranked
    assert not plan.remaining_service_normal_ranked
    assert plan.remaining_service_target_candidates == 3
    assert plan.remaining_service_normal_candidates == 0
    assert plan.remaining_service_normal_selected == 0
    assert plan.remaining_service_normal_cross_home_selected == 0


def test_residual_target_lrtf_keeps_a_need_and_slo_class_before_remaining_service():
    states = {
        0: SpecRhythmRuntimeState(
            request_index=0,
            home_batch_id=0,
            slo_tpot_ms=40.0,
            output_token_budget=256,
            delivered_tokens=1,
            decode_elapsed_ms=200.0,
            verification_rounds=16,
        ),
        1: SpecRhythmRuntimeState(
            request_index=1,
            home_batch_id=0,
            slo_tpot_ms=40.0,
            output_token_budget=256,
            delivered_tokens=225,
            verification_rounds=16,
        ),
        2: SpecRhythmRuntimeState(
            request_index=2,
            home_batch_id=0,
            slo_tpot_ms=50.0,
            slo_class="normal",
            output_token_budget=256,
            delivered_tokens=225,
            verification_rounds=16,
        ),
        3: SpecRhythmRuntimeState(
            request_index=3,
            home_batch_id=0,
            slo_tpot_ms=150.0,
            slo_class="loose",
            output_token_budget=256,
            delivered_tokens=33,
            verification_rounds=16,
        ),
    }
    states[0].slo_class = "tight"
    states[1].slo_class = "tight"
    controller = SpecRhythmPipelineController(states)
    _publish_ready(controller, states)

    plan = controller.build_plan(
        states,
        priority=True,
        projected_wait_ms=0.0,
        residual_remaining_service_target_first=True,
        merge_ready_homes=True,
        max_target_requests=3,
        verification_budget=12,
    )

    assert plan.target_request_indices == (0, 1, 2)
    assert plan.deferred_target_request_indices == (3,)
    assert plan.residual_remaining_service_target_ranked
    assert plan.residual_remaining_service_target_candidates == 3
    assert plan.residual_remaining_service_target_selected == 2


def test_drain_lrtf_disabled_preserves_target_only_legacy_plan():
    states = {
        index: SpecRhythmRuntimeState(
            request_index=index,
            home_batch_id=index % 2,
            output_token_budget=256,
            delivered_tokens=1 if index == 6 else 65,
            verification_rounds=1 if index == 6 else 16,
        )
        for index in range(8)
    }
    controller = SpecRhythmPipelineController(states)
    _publish_ready(controller, (0, 2, 4))

    plan = controller.build_plan(
        states,
        remaining_service_first=False,
        merge_ready_homes=True,
        max_target_requests=2,
        verification_budget=8,
    )

    assert plan.normal_draft_request_indices == (1, 3, 5, 7)
    assert not plan.remaining_service_target_ranked
    assert not plan.remaining_service_normal_ranked
    assert plan.remaining_service_target_candidates == 0
    assert plan.remaining_service_normal_candidates == 0
    assert plan.remaining_service_normal_selected == 0
    assert plan.remaining_service_normal_cross_home_selected == 0


def test_goodput_edf_does_not_let_terminally_missed_request_displace_feasible_one():
    states = {
        0: SpecRhythmRuntimeState(
            request_index=0,
            home_batch_id=0,
            slo_tpot_ms=40.0,
            output_token_budget=10,
            delivered_tokens=1,
            decode_elapsed_ms=450.0,
        ),
        1: SpecRhythmRuntimeState(
            request_index=1,
            home_batch_id=0,
            slo_tpot_ms=40.0,
            output_token_budget=10,
            delivered_tokens=1,
            decode_elapsed_ms=300.0,
        ),
        2: SpecRhythmRuntimeState(
            request_index=2,
            home_batch_id=0,
            slo_tpot_ms=150.0,
            output_token_budget=10,
            delivered_tokens=1,
            decode_elapsed_ms=300.0,
        ),
    }
    controller = SpecRhythmPipelineController(states)
    controller.publish([controller.new_ticket(index, gamma=4, eager=False) for index in states])

    plan = controller.build_plan(
        states,
        priority=True,
        projected_wait_ms=50.0,
        goodput_edf=True,
        merge_ready_homes=True,
        max_target_requests=1,
    )

    assert plan.target_request_indices == (1,)
    assert plan.deferred_target_request_indices == (0, 2)


def test_target_slo_first_precedes_larger_progress_gap_from_relaxed_class():
    states = {
        0: SpecRhythmRuntimeState(
            request_index=0,
            home_batch_id=0,
            slo_tpot_ms=40.0,
            delivered_tokens=8,
            decode_elapsed_ms=240.0,
        ),
        1: SpecRhythmRuntimeState(
            request_index=1,
            home_batch_id=0,
            slo_tpot_ms=150.0,
            delivered_tokens=1,
            decode_elapsed_ms=1200.0,
        ),
    }
    controller = SpecRhythmPipelineController(states)
    controller.publish([controller.new_ticket(index, gamma=4, eager=False) for index in states])

    legacy = controller.build_plan(
        states,
        priority=True,
        projected_wait_ms=100.0,
        merge_ready_homes=True,
        max_target_requests=1,
    )
    assert legacy.target_request_indices == (1,)

    strict_first = controller.build_plan(
        states,
        priority=True,
        projected_wait_ms=100.0,
        target_slo_first=True,
        merge_ready_homes=True,
        max_target_requests=1,
    )
    assert strict_first.target_request_indices == (0,)
    assert strict_first.deferred_target_request_indices == (1,)


def test_urgent_target_guard_defers_only_loose_ready_proposals():
    states = {
        index: SpecRhythmRuntimeState(
            request_index=index,
            home_batch_id=0,
            slo_tpot_ms=(40.0, 50.0, 150.0)[index],
            slo_class=("tight", "normal", "loose")[index],
        )
        for index in range(3)
    }
    controller = SpecRhythmPipelineController(states)
    controller.publish([controller.new_ticket(index, gamma=4, eager=False) for index in states])

    guarded = controller.build_plan(
        states,
        priority=True,
        merge_ready_homes=True,
        defer_loose=True,
    )

    assert guarded.target_request_indices == (0, 1)
    assert guarded.deferred_target_request_indices == (2,)
    assert controller.ready[2].lifecycle is ProposalLifecycle.AVAILABLE

    released = controller.build_plan(
        states,
        priority=True,
        merge_ready_homes=True,
        defer_loose=False,
    )
    assert released.target_request_indices == (0, 1, 2)


def test_ready_budget_accepts_explicit_candidate_counts():
    states = _states(2)
    states[1].home_batch_id = 0
    controller = SpecRhythmPipelineController(states)
    controller.publish([controller.new_ticket(index, gamma=8, eager=False) for index in states])
    plan = controller.build_plan(
        [0, 1],
        verification_budget=6,
        ready_candidate_counts={0: 3, 1: 3},
    )
    assert plan.target_candidate_budgets == {0: 3, 1: 3}


def test_oversized_ready_proposal_is_rejected_without_payload_mutation():
    controller = SpecRhythmPipelineController(_states(1))
    ticket = controller.new_ticket(0, gamma=9, eager=False)
    controller.publish([ticket])
    with pytest.raises(ValueError, match="rebuild or ancestor-safely prune"):
        controller.build_plan([0], verification_budget=8)
    assert controller.ready[0] is ticket
    assert ticket.gamma == 9
    assert ticket.lifecycle is ProposalLifecycle.AVAILABLE


def test_generic_scheduler_enforces_existing_ready_budget():
    scheduler = SpecRhythmScheduler(
        SpecRhythmBudgetShaper(min_gamma=1, max_gamma=8, verification_budget=8),
    )
    for index in range(2):
        scheduler.admit(index, home_batch_id=0)
    scheduler.controller.publish(
        [
            scheduler.controller.new_ticket(0, gamma=4, eager=False),
            scheduler.controller.new_ticket(1, gamma=8, eager=False),
        ]
    )
    schedule = scheduler.schedule(projected_wait_ms=0.0, context_len=32)
    assert sum(schedule.execution.target_candidate_budgets.values()) <= 8
    assert schedule.execution.deferred_target_request_indices


def test_full_acceptance_promotes_matching_eager_continuation():
    states = _states(2)
    controller = SpecRhythmPipelineController(states)
    normal = controller.new_ticket(0, gamma=3, eager=False)
    controller.publish([normal])
    eager = controller.new_ticket(0, gamma=2, eager=True)
    controller.publish([eager])

    promoted = controller.finish_verification(
        0,
        fully_accepted=True,
        proposed_tokens=3,
        accepted_tokens=3,
        delivered_tokens=3,
        draft_confidence=0.8,
        ema_alpha=0.2,
    )
    assert promoted is eager
    assert eager.lifecycle is ProposalLifecycle.AVAILABLE
    assert controller.ready[0] is eager
    assert states[0].prefix_epoch == eager.required_prefix_epoch == 1
    assert states[0].acceptance_ema == pytest.approx(1.0)
    assert states[0].full_acceptance_ema == pytest.approx(1.0)


def test_dual_model_scheduler_runs_both_runners_and_returns_schedule():
    scheduler = SpecRhythmScheduler(SpecRhythmBudgetShaper(min_gamma=1, max_gamma=2), max_num_seqs=2)
    scheduler.admit(0)
    calls = []

    def runner(schedule, role):
        calls.append((role, schedule.execution.phase))
        return role

    adapter = PearlDualModelScheduler(scheduler, runner, runner)
    result = adapter.execute_step(projected_wait_ms=0.0, context_len=8)
    assert {value[0] for value in calls} == {"draft", "target"}
    assert result.draft_result in {"draft", "target"}
    assert result.target_result in {"draft", "target"}
    assert result.elapsed_seconds >= 0.0


def test_dual_model_scheduler_records_real_worker_overlap():
    scheduler = SpecRhythmScheduler(SpecRhythmBudgetShaper(min_gamma=1, max_gamma=2), max_num_seqs=2)
    scheduler.admit(0)
    barrier = threading.Barrier(2)

    def runner(schedule, role):
        barrier.wait(timeout=1.0)
        time.sleep(0.01)
        return role

    result = PearlDualModelScheduler(scheduler, runner, runner).execute_step(projected_wait_ms=0.0, context_len=8)
    assert result.overlapped
    assert result.overlap_seconds > 0.0
    assert result.draft_elapsed_seconds > 0.0
    assert result.target_elapsed_seconds > 0.0


def test_scheduler_attaches_tree_plans_to_the_fixed_budget():
    scheduler = SpecRhythmScheduler(
        SpecRhythmBudgetShaper(
            min_gamma=1,
            max_gamma=4,
            verification_budget=4,
        ),
        max_num_seqs=2,
        tree_width=2,
        tree_max_depth=2,
        tree_max_model_len=16,
    )
    scheduler.admit(0)
    schedule = scheduler.schedule(
        projected_wait_ms=0.0,
        context_len=4,
        draft_token_budget=2,
        prefix_lengths={0: 4},
    )
    assert schedule.tree_enabled
    assert set(schedule.tree_plans) == {0}
    tree_plan = schedule.tree_plans[0]
    assert tree_plan.candidate_budget == schedule.budget.normal_budgets[0]
    assert tree_plan.candidate_budget <= schedule.budget.verification_roof


def test_rejection_discards_eager_continuation_and_advances_epoch():
    states = _states(2)
    controller = SpecRhythmPipelineController(states)
    normal = controller.new_ticket(0, gamma=4, eager=False)
    controller.publish([normal])
    eager = controller.new_ticket(0, gamma=3, eager=True)
    controller.publish([eager])

    promoted = controller.finish_verification(
        0,
        fully_accepted=False,
        proposed_tokens=4,
        accepted_tokens=1,
        delivered_tokens=2,
        draft_confidence=0.7,
        ema_alpha=0.2,
    )
    assert promoted is None
    assert eager.lifecycle is ProposalLifecycle.INVALIDATED
    assert 0 not in controller.ready
    assert 0 not in controller.staged_eager
    assert states[0].prefix_epoch == 1
    # Token acceptance and full-window continuation probability deliberately
    # learn different quantities from the same verification outcome.
    assert states[0].acceptance_ema == pytest.approx(0.85)
    assert states[0].full_acceptance_ema == pytest.approx(0.8)
    assert states[0].expected_continuation_benefit == pytest.approx(0.752)


def test_stale_mailbox_is_rejected_before_state_mutation():
    states = _states(1)
    controller = SpecRhythmPipelineController(states)
    ticket = controller.new_ticket(0, gamma=2, eager=False)
    controller.publish([ticket])
    states[0].prefix_epoch += 1
    with pytest.raises(RuntimeError, match="stale proposal"):
        controller.finish_verification(
            0,
            fully_accepted=True,
            proposed_tokens=2,
            accepted_tokens=2,
            delivered_tokens=2,
            draft_confidence=None,
            ema_alpha=0.2,
        )
    assert controller.ready[0] is ticket
    assert ticket.lifecycle is ProposalLifecycle.AVAILABLE
    assert states[0].delivered_tokens == 0
    assert states[0].verification_rounds == 0


def test_validate_verification_checks_routing_before_mutation():
    controller = SpecRhythmPipelineController(_states(1))
    ticket = controller.new_ticket(0, gamma=2, eager=False)
    controller.publish([ticket])
    assert controller.validate_verification(0) is ticket
    ticket.home_batch_id = 1
    with pytest.raises(RuntimeError, match="routing/lifecycle"):
        controller.validate_verification(0)
    assert controller.ready[0] is ticket
    assert ticket.lifecycle is ProposalLifecycle.AVAILABLE


def test_inactive_request_invalidates_ready_and_staged_payloads():
    states = _states(2)
    controller = SpecRhythmPipelineController(states)
    ready = controller.new_ticket(0, gamma=2, eager=False)
    controller.publish([ready])
    controller.build_plan([1])
    assert ready.lifecycle is ProposalLifecycle.INVALIDATED
    assert controller.ready == {}
