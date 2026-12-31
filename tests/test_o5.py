from dataclasses import replace
from math import inf, nan

import pytest

from examples.reference import reference
from plaqu_optim.cost import evaluate_plan
from plaqu_optim.greedy import greedy_plan
from plaqu_optim.models import Distance, Plan, Visit
from plaqu_optim.tabu import NeighborCandidate, optimize_tabu, tabu_search
from plaqu_optim.validator import validate_plan


def _plan(tag: str) -> Plan:
    return Plan(visits=(Visit(tag, "A"),))


def _dense_scenario():
    scenario, _ = reference()
    extra = (
        Distance("O", "B", 8), Distance("B", "O", 8),
        Distance("A", "C", 7), Distance("C", "A", 7),
        Distance("A", "O", 8), Distance("O", "C", 5),
        Distance("B", "A", 3), Distance("C", "B", 4),
    )
    return replace(scenario, distances=scenario.distances + extra)


def test_tabu_blocks_inverse_move_for_tenure_then_allows_it():
    scenario, _ = reference()
    plans = {name: _plan(name) for name in ("A", "B", "C", "D", "E")}
    costs = {
        plans["A"]: 20.0,
        plans["B"]: 25.0,
        plans["C"]: 30.0,
        plans["D"]: 35.0,
        plans["E"]: 40.0,
    }
    chosen_sequence: list[str] = []

    def generate(current: Plan):
        name = current.visits[0].id
        chosen_sequence.append(name)
        if name == "A":
            return [NeighborCandidate(plans["B"], "A->B", "B->A")]
        if name == "B":
            # "B->A" is tabu (recorded at iter 1, tenure 2 -> blocked at iters 2 and 3)
            return [
                NeighborCandidate(plans["A"], "B->A", "A->B"),
                NeighborCandidate(plans["C"], "B->C", "C->B"),
            ]
        if name == "C":
            # "B->A" is still tabu at iter 3
            return [
                NeighborCandidate(plans["A"], "B->A", "A->B"),
                NeighborCandidate(plans["D"], "C->D", "D->C"),
            ]
        if name == "D":
            # At iter 4, "B->A" has expired (expiry = 1 + 2 = 3 < 4)
            return [
                NeighborCandidate(plans["A"], "B->A", "A->B"),
                NeighborCandidate(plans["E"], "D->E", "E->D"),
            ]
        return []

    result = tabu_search(
        scenario,
        plans["A"],
        generate,
        max_iterations=4,
        max_without_improvement=10,
        tabu_tenure=2,
        evaluator=lambda _s, plan: costs[plan],
    )

    assert chosen_sequence == ["A", "B", "C", "D"]
    assert result.plan == plans["A"]
    assert result.cost == 20.0
    assert result.initial_cost == 20.0
    assert result.iterations == 4
    assert result.improvements == 0
    assert result.stop_reason == "max_iterations"


def test_tabu_aspiration_overrides_ban_when_strictly_better_than_best():
    scenario, _ = reference()
    start, detour, improved, worse = (_plan(n) for n in ("S", "D", "I", "W"))
    costs = {start: 20.0, detour: 25.0, improved: 15.0, worse: 22.0}
    seen_moves: list[str] = []

    def generate(current: Plan):
        name = current.visits[0].id
        seen_moves.append(name)
        if name == "S":
            return [NeighborCandidate(detour, "S->D", "D->S")]
        if name == "D":
            # "D->S" is tabu with tenure 5, but cost 15 strictly beats best 20.
            return [
                NeighborCandidate(improved, "D->S", "S->D"),
                NeighborCandidate(worse, "D->W", "W->D"),
            ]
        return []

    result = tabu_search(
        scenario,
        start,
        generate,
        max_iterations=2,
        max_without_improvement=5,
        tabu_tenure=5,
        evaluator=lambda _s, plan: costs[plan],
    )

    assert seen_moves == ["S", "D"]
    assert result.plan == improved
    assert result.cost == 15.0
    assert result.initial_cost == 20.0
    assert result.improvements == 1


def test_tabu_does_not_aspirate_on_tie_or_float_noise():
    scenario, _ = reference()
    start, detour, tied, noise, fallback = (_plan(n) for n in ("S", "D", "T", "N", "F"))
    costs = {
        start: 20.0,
        detour: 25.0,
        tied: 20.0,
        noise: 20.0 - 1e-12,
        fallback: 30.0,
    }

    def generate(current: Plan):
        name = current.visits[0].id
        if name == "S":
            return [NeighborCandidate(detour, "S->D", "D->S")]
        if name == "D":
            return [
                NeighborCandidate(tied, "D->S", "S->D"),
                NeighborCandidate(noise, "D->S", "S->D"),
                NeighborCandidate(fallback, "D->F", "F->D"),
            ]
        return []

    result = tabu_search(
        scenario,
        start,
        generate,
        max_iterations=2,
        max_without_improvement=5,
        tabu_tenure=5,
        evaluator=lambda _s, plan: costs[plan],
    )

    assert result.plan == start
    assert result.cost == 20.0
    assert result.improvements == 0


def test_tabu_accepts_temporary_increase_to_escape_local_minimum():
    scenario, _ = reference()
    local_min, ridge, optimum = (_plan(n) for n in ("L", "R", "O"))
    costs = {local_min: 50.0, ridge: 60.0, optimum: 20.0}

    def generate(current: Plan):
        name = current.visits[0].id
        if name == "L":
            return [NeighborCandidate(ridge, "L->R", "R->L")]
        if name == "R":
            return [NeighborCandidate(optimum, "R->O", "O->R")]
        return []

    result = tabu_search(
        scenario,
        local_min,
        generate,
        max_iterations=5,
        max_without_improvement=5,
        tabu_tenure=3,
        evaluator=lambda _s, plan: costs[plan],
    )

    assert result.initial_cost == 50.0
    assert result.cost == 20.0
    assert result.plan == optimum
    assert result.improvements == 1


def test_tabu_improves_o3_greedy_on_reference_with_default_o1_evaluator():
    scenario, ref_plan = reference()
    greedy = greedy_plan(scenario)
    assert greedy.breakdown.total == 80.0
    assert validate_plan(scenario, ref_plan).is_valid

    def generate(current: Plan):
        if current == greedy.plan:
            return [NeighborCandidate(ref_plan, "add_ref", "remove_ref")]
        return []

    result = tabu_search(
        scenario,
        greedy.plan,
        generate,
        max_iterations=10,
        max_without_improvement=5,
        tabu_tenure=3,
    )

    assert result.initial_cost == 80.0
    assert result.cost == 22.0
    assert result.cost <= greedy.breakdown.total
    assert result.plan == ref_plan
    assert evaluate_plan(scenario, result.plan).total == 22.0
    assert validate_plan(scenario, result.plan).is_valid
    assert result.stop_reason == "no_admissible_neighbor"


def test_tabu_never_returns_worse_than_o3_greedy_on_dense_scenario():
    scenario = _dense_scenario()
    greedy = greedy_plan(scenario)
    empty = Plan()
    assert greedy.breakdown.total == 22.0

    def generate(current: Plan):
        if current == greedy.plan:
            return [NeighborCandidate(empty, "clear", "restore")]
        return [NeighborCandidate(greedy.plan, "restore", "clear")]

    # With tabu_tenure=2, returning to greedy.plan (cost 22, tie not aspiration) is blocked.
    result = tabu_search(
        scenario,
        greedy.plan,
        generate,
        max_iterations=6,
        max_without_improvement=3,
        tabu_tenure=2,
    )

    assert result.initial_cost == 22.0
    assert result.cost == 22.0
    assert result.cost <= greedy.breakdown.total
    assert result.plan == greedy.plan
    assert result.stop_reason == "no_admissible_neighbor"


def test_tabu_stops_on_max_without_improvement():
    scenario, _ = reference()
    plans = [_plan(str(i)) for i in range(6)]
    costs = {plan: 10.0 + index for index, plan in enumerate(plans)}

    def generate(current: Plan):
        index = int(current.visits[0].id)
        if index + 1 < len(plans):
            return [NeighborCandidate(plans[index + 1], f"{index}->{index + 1}", f"{index + 1}->{index}")]
        return []

    result = tabu_search(
        scenario,
        plans[0],
        generate,
        max_iterations=10,
        max_without_improvement=3,
        tabu_tenure=2,
        evaluator=lambda _s, plan: costs[plan],
    )

    assert result.iterations == 3
    assert result.improvements == 0
    assert result.plan == plans[0]
    assert result.cost == 10.0
    assert result.stop_reason == "max_without_improvement"


def test_tabu_stops_when_all_neighbors_are_tabu_without_aspiration():
    scenario, _ = reference()
    a, b = _plan("A"), _plan("B")
    costs = {a: 10.0, b: 15.0}

    def generate(current: Plan):
        if current == a:
            return [NeighborCandidate(b, "A->B", "B->A")]
        return [NeighborCandidate(a, "B->A", "A->B")]

    result = tabu_search(
        scenario,
        a,
        generate,
        max_iterations=10,
        max_without_improvement=10,
        tabu_tenure=3,
        evaluator=lambda _s, plan: costs[plan],
    )

    assert result.iterations == 1
    assert result.stop_reason == "no_admissible_neighbor"
    assert result.plan == a
    assert result.cost == 10.0


def test_tabu_stops_on_empty_neighborhood_immediately():
    scenario, _ = reference()
    empty = Plan()

    result = tabu_search(scenario, empty, lambda _: [])

    assert result.iterations == 0
    assert result.improvements == 0
    assert result.cost == 80.0
    assert result.initial_cost == 80.0
    assert result.plan == empty
    assert result.stop_reason == "no_admissible_neighbor"
    assert result.runtime_ms >= 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iterations": 0},
        {"max_iterations": -1},
        {"max_iterations": True},
        {"max_without_improvement": 0},
        {"max_without_improvement": 1.5},
        {"tabu_tenure": 0},
        {"tabu_tenure": False},
    ],
)
def test_tabu_rejects_invalid_limits(kwargs):
    scenario, _ = reference()
    with pytest.raises(ValueError):
        tabu_search(scenario, Plan(), lambda _: [], **kwargs)


def test_tabu_rejects_non_plan_initial_and_invalid_neighbor_types():
    scenario, _ = reference()
    greedy_result = greedy_plan(scenario)
    with pytest.raises(TypeError):
        tabu_search(scenario, greedy_result, lambda _: [])  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        tabu_search(scenario, Plan(), lambda _: [Plan()])  # type: ignore[list-item]


@pytest.mark.parametrize("bad_score", [nan, inf, -inf, True, "22"])
def test_tabu_rejects_invalid_evaluator_scores(bad_score):
    scenario, _ = reference()
    with pytest.raises(ValueError):
        tabu_search(scenario, Plan(), lambda _: [], evaluator=lambda _s, _p: bad_score)


def test_optimize_tabu_with_real_o4_on_dense_scenario():
    scenario = _dense_scenario()
    greedy = greedy_plan(scenario)

    result = optimize_tabu(
        scenario,
        max_iterations=10,
        max_without_improvement=5,
        tabu_tenure=3,
    )

    assert result.initial_cost == greedy.breakdown.total == 22.0
    assert result.cost <= greedy.breakdown.total
    assert validate_plan(scenario, result.plan).is_valid
    assert evaluate_plan(scenario, result.plan).total == result.cost
    assert result.runtime_ms >= 0.0


def test_optimize_tabu_with_real_o4_improves_from_empty_plan():
    scenario = _dense_scenario()

    result = optimize_tabu(
        scenario,
        initial_plan=Plan(),
        max_iterations=15,
        max_without_improvement=5,
        tabu_tenure=3,
    )

    assert result.initial_cost == 80.0
    assert result.cost < result.initial_cost
    assert result.improvements >= 1
    assert validate_plan(scenario, result.plan).is_valid
    assert evaluate_plan(scenario, result.plan).total == result.cost


def test_optimize_tabu_with_real_o4_on_sparse_reference():
    scenario, ref_plan = reference()

    from_greedy = optimize_tabu(scenario, max_iterations=5, max_without_improvement=3, tabu_tenure=2)
    assert from_greedy.initial_cost == 80.0
    assert from_greedy.cost == 80.0
    assert from_greedy.stop_reason == "no_admissible_neighbor"

    from_ref = optimize_tabu(
        scenario,
        initial_plan=ref_plan,
        max_iterations=5,
        max_without_improvement=3,
        tabu_tenure=2,
    )
    assert from_ref.initial_cost == 22.0
    assert from_ref.cost <= 22.0
    assert validate_plan(scenario, from_ref.plan).is_valid


def test_optimize_tabu_is_deterministic_and_validates_mode():
    scenario = _dense_scenario()
    first = optimize_tabu(scenario, max_iterations=8, max_without_improvement=4, tabu_tenure=2)
    second = optimize_tabu(scenario, max_iterations=8, max_without_improvement=4, tabu_tenure=2)

    assert first.plan == second.plan
    assert first.cost == second.cost
    assert first.iterations == second.iterations
    assert first.improvements == second.improvements
    assert first.stop_reason == second.stop_reason

    with pytest.raises(ValueError):
        optimize_tabu(scenario, mode="invalid")  # type: ignore[arg-type]
