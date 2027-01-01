from examples.reference import reference
from examples.simulation import curated_cases
from examples.visit_modes import with_intermediate_stop
from plaqu_optim.simulation import compare_scenarios, compare_strategies, format_comparison_table
from plaqu_optim.visit_modes import check_visits


def test_o6_preserves_real_detour_and_baseline():
    scenario, _, _ = with_intermediate_stop()
    report = compare_strategies(scenario, include_visit_modes=True, max_iterations=1000)
    rows = {row.strategy: row for row in report.results}
    combined, separated = rows["tabu_combined"], rows["tabu_separated"]
    assert (combined.total_cost, separated.total_cost) == (23, 26)
    assert (combined.visit_count, separated.visit_count) == (4, 5)
    assert combined.shortage_units == separated.shortage_units == 0
    assert separated.gain_vs_baseline == report.baseline_cost - 26
    assert check_visits(scenario, separated.plan, "separated")[-1].departure == 0
    assert "tabu_separated" in format_comparison_table([report])


def test_empty_separated_route_reports_shortage_and_stop():
    report = compare_strategies(reference()[0], include_visit_modes=True)
    separated = next(row for row in report.results if row.strategy == "tabu_separated")
    assert separated.visit_count == separated.iterations == 0
    assert separated.shortage_units == 7
    assert separated.stop_reason == "no_admissible_neighbor"
    assert separated.gain_vs_baseline == 0


def test_campaign_keeps_original_results_and_exact_reference():
    original = compare_scenarios(curated_cases())
    extended = compare_scenarios(curated_cases(), include_visit_modes=True)
    for before, after in zip(original, extended, strict=True):
        old = {r.strategy: r.total_cost for r in before.results}
        new = {r.strategy: r.total_cost for r in after.results}
        assert old.items() <= new.items()
        assert new.keys() - old.keys() == {"tabu_combined", "tabu_separated"}
