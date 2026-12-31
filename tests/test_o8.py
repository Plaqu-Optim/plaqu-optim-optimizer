from dataclasses import replace
from datetime import date
from math import inf, nan

import pytest

from examples.reference import reference
from examples.small_exact import (
    partial_capacity_three_hospitals,
    reference_abc_fixed,
    two_hospital_choice,
)
from plaqu_optim.cost import evaluate_plan
from plaqu_optim.exact import (
    compare_with_tabu,
    compute_optimality_gap,
    enumerate_exact_plans,
    enumerate_exact_routes,
    fixed_route_neighbor_generator,
)
from plaqu_optim.greedy import greedy_plan
from plaqu_optim.models import Hospital, Plan, Scenario, Transfer
from plaqu_optim.tabu import NeighborCandidate, o4_neighbor_generator
from plaqu_optim.validator import validate_plan


def test_exact_routes_on_reference_abc_fixed():
    scenario, transfers = reference_abc_fixed()
    result = enumerate_exact_routes(
        scenario, transfers, instance_name="reference_abc_fixed"
    )

    assert result.instance_name == "reference_abc_fixed"
    assert result.quantities_mode == "fixed"
    assert result.optimal_cost == 22.0
    assert result.evaluated_plans == 6
    assert result.feasible_plans == 1
    assert [v.hospital_id for v in result.best_plan.visits] == ["A", "B", "C"]
    assert validate_plan(scenario, result.best_plan).is_valid
    assert evaluate_plan(scenario, result.best_plan).total == 22.0


def test_exact_plans_on_reference_abc_optimized():
    scenario, _ = reference()
    result = enumerate_exact_plans(scenario, instance_name="reference_abc_optimized")

    assert result.quantities_mode == "optimized"
    assert result.optimal_cost == 22.0
    assert validate_plan(scenario, result.best_plan).is_valid
    assert [v.hospital_id for v in result.best_plan.visits] == ["A", "B", "C"]
    assert sum(t.quantity for t in result.best_plan.transfers) == 7


def test_exact_plans_on_two_hospital_choice():
    scenario = two_hospital_choice()
    result = enumerate_exact_plans(scenario, instance_name="two_hospital_choice")

    assert result.quantities_mode == "optimized"
    assert result.evaluated_plans == 5
    assert result.feasible_plans == 3
    assert result.optimal_cost == 12.0
    assert result.optimal_breakdown.transport == 10.0
    assert result.optimal_breakdown.shortage == 0.0
    assert result.optimal_breakdown.expiration == 2.0
    assert [v.hospital_id for v in result.best_plan.visits] == ["A", "B"]
    assert [(t.lot_id, t.destination_id, t.quantity) for t in result.best_plan.transfers] == [
        ("AX", "B", 2)
    ]
    assert validate_plan(scenario, result.best_plan).is_valid


def test_exact_plans_on_partial_capacity_three_hospitals():
    scenario = partial_capacity_three_hospitals()
    result = enumerate_exact_plans(
        scenario, instance_name="partial_capacity_three_hospitals"
    )

    assert result.quantities_mode == "optimized"
    assert result.evaluated_plans == 33
    assert result.feasible_plans == 7
    assert result.optimal_cost == 33.0
    assert result.optimal_breakdown.transport == 9.0
    assert result.optimal_breakdown.shortage == 20.0
    assert result.optimal_breakdown.expiration == 4.0
    assert [v.hospital_id for v in result.best_plan.visits] == ["A", "B"]
    assert [(t.lot_id, t.destination_id, t.quantity) for t in result.best_plan.transfers] == [
        ("AX", "B", 2)
    ]
    assert validate_plan(scenario, result.best_plan).is_valid


def test_exact_enumeration_is_reproducible():
    scenario = partial_capacity_three_hospitals()
    first = enumerate_exact_plans(scenario, instance_name="repro")
    second = enumerate_exact_plans(scenario, instance_name="repro")

    assert first.best_plan == second.best_plan
    assert first.optimal_cost == second.optimal_cost
    assert first.evaluated_plans == second.evaluated_plans
    assert first.feasible_plans == second.feasible_plans


def test_compute_optimality_gap_absolute_and_percentage():
    scenario = two_hospital_choice()
    exact = enumerate_exact_plans(scenario, instance_name="two_hospital_choice")

    gap_zero = compute_optimality_gap(exact, 12.0, exact.best_plan)
    assert gap_zero.absolute_gap == 0.0
    assert gap_zero.relative_gap_percent == 0.0

    gap_pos = compute_optimality_gap(exact, 15.0, Plan())
    assert gap_pos.exact_cost == 12.0
    assert gap_pos.tabu_cost == 15.0
    assert gap_pos.absolute_gap == 3.0
    assert gap_pos.relative_gap_percent == pytest.approx(25.0)


def test_compute_optimality_gap_when_exact_cost_is_zero():
    day = date(2026, 12, 1)
    scenario = Scenario(
        date=day,
        hospitals=(Hospital("A"),),
        lots=(),
        demands=(),
        depot_id="O",
        distances=(),
        vehicle_capacity=2,
    )
    exact = enumerate_exact_plans(scenario, instance_name="zero_cost")
    assert exact.optimal_cost == 0.0

    gap = compute_optimality_gap(exact, 5.0, Plan())
    assert gap.absolute_gap == 5.0
    assert gap.relative_gap_percent is None


def test_compare_with_tabu_bridges_exact_and_o5():
    scenario, transfers = reference_abc_fixed()
    exact = enumerate_exact_routes(scenario, transfers, instance_name="abc_fixed")
    empty = Plan()

    def generate(current: Plan):
        if current == empty:
            return [NeighborCandidate(exact.best_plan, "use_ref", "clear")]
        return []

    gap = compare_with_tabu(
        exact,
        scenario,
        empty,
        generate,
        max_iterations=5,
        max_without_improvement=3,
        tabu_tenure=2,
    )

    assert gap.quantities_mode == "fixed"
    assert gap.exact_cost == 22.0
    assert gap.tabu_cost == 22.0
    assert gap.absolute_gap == 0.0
    assert gap.relative_gap_percent == 0.0


def test_enumerate_exact_routes_rejects_infeasible_fixed_transfers():
    scenario, transfers = reference_abc_fixed()
    tiny_vehicle = replace(scenario, vehicle_capacity=2)
    with pytest.raises(ValueError):
        enumerate_exact_routes(tiny_vehicle, transfers)

    with pytest.raises(ValueError):
        enumerate_exact_routes(
            scenario, (Transfer("bad", "UNKNOWN", "B", 1),)
        )


def test_enumerate_exact_plans_rejects_invalid_max_transfers():
    scenario = two_hospital_choice()
    with pytest.raises(ValueError):
        enumerate_exact_plans(scenario, max_transfers=-1)
    with pytest.raises(ValueError):
        enumerate_exact_plans(scenario, max_transfers=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_cost", [nan, inf, -inf, True, "12"])
def test_compute_optimality_gap_rejects_invalid_tabu_cost(bad_cost):
    scenario = two_hospital_choice()
    exact = enumerate_exact_plans(scenario)
    with pytest.raises(ValueError):
        compute_optimality_gap(exact, bad_cost, Plan())


def test_o8_real_gap_reference_abc_fixed_with_o4_relocate_only():
    scenario, ref_plan = reference()
    exact = enumerate_exact_routes(
        scenario, ref_plan.transfers, instance_name="reference_abc_fixed"
    )
    gap = compare_with_tabu(
        exact,
        scenario,
        ref_plan,
        fixed_route_neighbor_generator(scenario),
        max_iterations=20,
        max_without_improvement=10,
        tabu_tenure=3,
    )

    assert gap.quantities_mode == "fixed"
    assert gap.exact_cost == 22.0
    assert gap.tabu_cost == 22.0
    assert gap.tabu_cost >= gap.exact_cost
    assert gap.absolute_gap == 0.0
    assert gap.relative_gap_percent == 0.0


def test_o8_real_gap_two_hospital_choice_with_o4():
    scenario = two_hospital_choice()
    exact = enumerate_exact_plans(scenario, instance_name="two_hospital_choice")

    for start_plan in (greedy_plan(scenario).plan, Plan()):
        gap = compare_with_tabu(
            exact,
            scenario,
            start_plan,
            o4_neighbor_generator(scenario),
            max_iterations=20,
            max_without_improvement=10,
            tabu_tenure=3,
        )
        assert gap.quantities_mode == "optimized"
        assert gap.exact_cost == 12.0
        assert gap.tabu_cost == 12.0
        assert gap.absolute_gap == 0.0
        assert gap.relative_gap_percent == 0.0


def test_o8_real_gap_partial_capacity_with_o4():
    scenario = partial_capacity_three_hospitals()
    exact = enumerate_exact_plans(
        scenario, instance_name="partial_capacity_three_hospitals"
    )

    for start_plan in (greedy_plan(scenario).plan, Plan()):
        gap = compare_with_tabu(
            exact,
            scenario,
            start_plan,
            o4_neighbor_generator(scenario),
            max_iterations=20,
            max_without_improvement=10,
            tabu_tenure=3,
        )
        assert gap.quantities_mode == "optimized"
        assert gap.exact_cost == 33.0
        assert gap.tabu_cost == 33.0
        assert gap.absolute_gap == 0.0
        assert gap.relative_gap_percent == 0.0
        assert validate_plan(scenario, gap.tabu_plan).is_valid
