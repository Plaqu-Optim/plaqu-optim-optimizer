from dataclasses import replace
import pytest

from examples.reference import reference
from examples.simulation import curated_cases
from examples.small_exact import partial_capacity_three_hospitals, two_hospital_choice
from plaqu_optim.models import CostParameters, Demand, Plan, Transfer, Visit
from plaqu_optim.simulation import (
    BenchmarkCase,
    compare_scenarios,
    compare_strategies,
    format_comparison_table,
)


def _deterministic_snapshot(comparison):
    """Retirer les temps d'exécution dépendants de la machine."""
    return (
        comparison.scenario_name,
        comparison.baseline_cost,
        tuple(
            (
                r.scenario_name,
                r.strategy,
                r.feasible,
                r.total_cost,
                r.transport_cost,
                r.shortage_cost,
                r.expiration_cost,
                r.distance_km,
                r.shortage_units,
                r.expired_units,
                r.visit_count,
                r.gain_vs_baseline,
                r.gain_percent,
                r.plan,
                r.iterations,
                r.improvements,
                r.stop_reason,
                r.evaluated_plans,
                r.feasible_plans,
            )
            for r in comparison.results
        ),
    )


def test_o6_reference_abc_strategies_and_gains():
    scenario, ref_plan = reference()
    comparison = compare_strategies(
        scenario,
        scenario_name="reference_abc",
        reference_plan=ref_plan,
        include_exact=True,
    )

    by_strategy = {r.strategy: r for r in comparison.results}
    assert list(by_strategy) == ["no_sharing", "fixed_reference", "greedy", "tabu", "exact"]
    assert all(r.feasible for r in comparison.results)

    assert comparison.baseline_cost == 80.0
    assert by_strategy["no_sharing"].total_cost == 80.0
    assert by_strategy["no_sharing"].gain_vs_baseline == 0.0
    assert by_strategy["no_sharing"].gain_percent == 0.0

    assert by_strategy["fixed_reference"].total_cost == 22.0
    assert by_strategy["fixed_reference"].gain_vs_baseline == 58.0
    assert by_strategy["fixed_reference"].gain_percent == pytest.approx(72.5)

    for row in comparison.results:
        assert row.total_cost == pytest.approx(
            row.transport_cost + row.shortage_cost + row.expiration_cost
        )
        assert row.gain_vs_baseline == pytest.approx(comparison.baseline_cost - row.total_cost)


def test_o6_small_instances_match_exact_option():
    cases = (
        BenchmarkCase("two_hospital_choice", two_hospital_choice(), include_exact=True),
        BenchmarkCase(
            "partial_capacity_three_hospitals",
            partial_capacity_three_hospitals(),
            include_exact=True,
        ),
    )
    comparisons = compare_scenarios(cases, max_iterations=20, max_without_improvement=10, tabu_tenure=3)
    by_name = {c.scenario_name: {r.strategy: r for r in c.results} for c in comparisons}

    for name in ("two_hospital_choice", "partial_capacity_three_hospitals"):
        strategies = by_name[name]
        assert list(strategies) == ["no_sharing", "greedy", "tabu", "exact"]
        assert all(r.feasible for r in strategies.values())
        assert strategies["exact"].evaluated_plans is not None
        assert strategies["exact"].feasible_plans is not None
        assert strategies["exact"].total_cost <= strategies["no_sharing"].total_cost
        assert strategies["exact"].total_cost <= strategies["greedy"].total_cost
        assert strategies["exact"].total_cost <= strategies["tabu"].total_cost

    assert by_name["partial_capacity_three_hospitals"]["exact"].shortage_units > 0


def test_o6_default_omits_exact_and_reference():
    scenario = two_hospital_choice()
    comparison = compare_strategies(scenario, scenario_name="two_hospital_choice")
    assert [r.strategy for r in comparison.results] == ["no_sharing", "greedy", "tabu"]


def test_o6_is_reproducible_and_does_not_mutate_inputs():
    scenario, ref_plan = reference()
    snapshot_before = (scenario, ref_plan)

    first = compare_strategies(scenario, scenario_name="ref", reference_plan=ref_plan)
    second = compare_strategies(scenario, scenario_name="ref", reference_plan=ref_plan)

    assert _deterministic_snapshot(first) == _deterministic_snapshot(second)
    assert (scenario, ref_plan) == snapshot_before


def test_o6_zero_baseline_and_empty_demands():
    scenario, _ = reference()
    zero_cost = replace(scenario, costs=CostParameters(per_km=0, per_shortage=0, per_expired=0))
    res = compare_strategies(zero_cost, scenario_name="zero_cost")
    assert res.baseline_cost == 0.0
    assert all(r.gain_percent is None for r in res.results)
    assert all(r.gain_vs_baseline == 0.0 for r in res.results)

    no_demand = replace(scenario, demands=(), lots=())
    res_empty = compare_strategies(no_demand, scenario_name="empty")
    assert res_empty.baseline_cost == 0.0
    assert all(r.total_cost == 0.0 and r.visit_count == 0 and r.feasible for r in res_empty.results)


def test_o6_rejects_infeasible_reference_plan():
    scenario, _ = reference()
    bad_plan = Plan(
        visits=(Visit("vC", "C", deliveries=("tY",)), Visit("vB", "B", pickups=("tY",))),
        transfers=(Transfer("tY", "BY", "C", 3),),
    )
    with pytest.raises(ValueError, match="infaisable"):
        compare_strategies(scenario, scenario_name="bad_ref", reference_plan=bad_plan)


def test_o6_partial_coverage_with_low_capacity():
    scenario, _ = reference()
    tight = replace(scenario, vehicle_capacity=1)
    comparison = compare_strategies(tight, scenario_name="tight_capacity")
    by_strategy = {r.strategy: r for r in comparison.results}
    assert all(r.feasible for r in comparison.results)
    assert by_strategy["no_sharing"].shortage_units == 7
    assert by_strategy["greedy"].shortage_units > 0
    assert by_strategy["tabu"].shortage_units > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scenario_name": ""},
        {"scenario_name": "   "},
        {"max_iterations": 0},
        {"max_without_improvement": 0},
        {"tabu_tenure": 0},
        {"max_iterations": True},
        {"max_transfers": -1},
    ],
)
def test_o6_rejects_invalid_parameters(kwargs):
    scenario, _ = reference()
    with pytest.raises(ValueError):
        compare_strategies(scenario, **kwargs)


def test_o6_rejects_empty_or_duplicate_cases():
    scenario, _ = reference()
    with pytest.raises(ValueError, match="au moins un"):
        compare_scenarios(())
    with pytest.raises(ValueError, match="dupliqué"):
        compare_scenarios((BenchmarkCase("dup", scenario), BenchmarkCase("dup", scenario)))


def test_o6_curated_example_and_table_formatter():
    comparisons = compare_scenarios(curated_cases())
    table = format_comparison_table(comparisons)
    assert "reference_abc" in table
    assert "two_hospital_choice" in table
    assert "partial_capacity_three_hospitals" in table
    assert "no_sharing" in table
    assert "greedy" in table
    assert "tabu" in table
    assert "exact" in table
