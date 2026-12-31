from dataclasses import replace

from examples.reference import reference
from plaqu_optim.cost import evaluate_plan
from plaqu_optim.greedy import Candidate, GreedyResult, build_greedy, greedy_plan
from plaqu_optim.models import Distance
from plaqu_optim.validator import validate_plan


def dense_scenario():
    scenario, _ = reference()
    extra = (
        Distance("O", "B", 8), Distance("B", "O", 8),
        Distance("A", "C", 7), Distance("C", "A", 7),
        Distance("A", "O", 8), Distance("O", "C", 5),
        Distance("B", "A", 3), Distance("C", "B", 4),
    )
    return replace(scenario, distances=scenario.distances + extra)


def test_greedy_on_official_reference_does_not_force_reference_plan():
    scenario, _ = reference()
    result = greedy_plan(scenario)
    assert result.validation.is_valid
    assert result.cost_history == (80.0,)
    assert result.breakdown.total == 80.0
    assert result.plan.visits == ()


def test_greedy_strict_improvement_on_denser_graph():
    scenario = dense_scenario()
    result = greedy_plan(scenario)
    assert result.validation.is_valid
    assert result.breakdown.total == evaluate_plan(scenario, result.plan).total
    costs = result.cost_history
    assert costs == (80.0, 51.0, 22.0)
    assert all(b < a - 1e-9 for a, b in zip(costs, costs[1:]))


def test_greedy_is_deterministic():
    scenario = dense_scenario()
    first = greedy_plan(scenario)
    second = greedy_plan(scenario)
    assert first.plan == second.plan
    assert first.cost_history == second.cost_history


def test_greedy_accepts_only_feasible_improving_insertions():
    scenario, _ = reference()
    candidates = [Candidate("AX", "A", "B", "X", scenario.date, 4)]
    result = build_greedy(
        candidates_for=lambda _: candidates,
        is_feasible=lambda plan: validate_plan(scenario, _to_official(plan)).is_valid,
        cost_of=lambda plan: evaluate_plan(scenario, _to_official(plan)).total,
    )
    assert result.plan.transfers == ()
    assert result.cost_history == (80.0,)


def test_greedy_on_empty_demands_returns_empty_plan():
    scenario, _ = reference()
    scenario = replace(scenario, demands=())
    result = greedy_plan(scenario)
    assert result.validation.is_valid
    assert result.plan == greedy_plan(scenario).plan
    assert result.breakdown.shortage == 0


def _to_official(plan):
    from plaqu_optim.greedy import to_official_plan
    return to_official_plan(plan)
