from dataclasses import replace

import pytest

from examples.reference import reference
from examples.visit_modes import with_intermediate_stop
from plaqu_optim.models import Distance
from plaqu_optim.tabu_modes import compare_tabu


def test_real_tabu_improves_bounded_start():
    scenario, _ = reference()
    scenario = replace(scenario, distances=(*scenario.distances, Distance("B", "O", 3)))
    runs = compare_tabu(scenario, max_iterations=1, max_without_improvement=1, tabu_tenure=2)
    for run in (runs.combined, runs.separated):
        assert run.greedy_attempts == run.result.iterations == 1
        assert run.result.cost <= run.result.initial_cost
    assert runs.combined.result.cost == 22
    assert runs.combined.result.improvements == 1
    assert runs.report.missing_in_separated == {("BY", "C"): 3}


def test_tabu_preserves_separated_detour():
    runs = compare_tabu(with_intermediate_stop()[0], max_iterations=1000,
                        max_without_improvement=1, tabu_tenure=5)
    assert (runs.combined.result.cost, runs.separated.result.cost) == (23, 26)
    assert runs.report.visit_delta == 1
    assert runs.report.shortage_delta == 0
    for run in (runs.combined, runs.separated):
        assert run.result.iterations == 1
        assert run.result.stop_reason == "max_without_improvement"


def test_tabu_retains_feasible_empty_plan_without_neighbors():
    runs = compare_tabu(reference()[0], max_iterations=100, max_without_improvement=20, tabu_tenure=5)
    assert runs.separated.result.iterations == 0
    assert runs.separated.result.stop_reason == "no_admissible_neighbor"
    assert runs.report.shortage_delta == 7


@pytest.mark.parametrize("key", ["max_iterations", "max_without_improvement", "tabu_tenure"])
def test_invalid_search_limits(key):
    options = dict(max_iterations=10, max_without_improvement=5, tabu_tenure=2)
    options[key] = 0
    with pytest.raises(ValueError):
        compare_tabu(reference()[0], **options)
