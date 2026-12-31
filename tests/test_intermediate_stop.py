from dataclasses import replace

import pytest

from examples.visit_modes import with_intermediate_stop
from plaqu_optim.cost import evaluate_plan
from plaqu_optim.visit_modes import VisitLoad, check_visits


def test_real_detour_preserves_all_transfers():
    scenario, combined, separated = with_intermediate_stop()
    assert combined.transfers == separated.transfers
    check_visits(scenario, combined, "combined")
    trace = check_visits(scenario, separated, "separated")
    assert trace[1:4] == (
        VisitLoad("vB", "B", 4, 0, 0), VisitLoad("vD", "D", 0, 0, 1), VisitLoad("vB-2", "B", 1, 1, 4),
    )
    assert trace[-1].departure == 0
    first = evaluate_plan(scenario, combined)
    second = evaluate_plan(scenario, separated)
    assert (first.distance_km, second.distance_km) == (21, 24)
    assert (first.total, second.total) == (23, 26)
    assert first.shortage == second.shortage == 0


def test_missing_return_edge_blocks_only_the_detour():
    scenario, combined, separated = with_intermediate_stop()
    scenario = replace(scenario, distances=scenario.distances[:-1])
    assert evaluate_plan(scenario, combined).total == 23
    with pytest.raises(ValueError, match="D -> B"):
        evaluate_plan(scenario, separated)
