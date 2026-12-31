from dataclasses import replace

import pytest

from examples.reference import reference
from examples.visit_modes import with_intermediate_stop
from plaqu_optim.comparison import compare_modes
from plaqu_optim.models import Distance, Plan, Transfer, Visit


def test_equal_coverage_with_detour():
    report = compare_modes(*with_intermediate_stop())
    assert (report.visit_delta, report.distance_delta, report.cost_delta) == (1, 3, 3)
    assert report.shortage_delta == 0
    assert report.missing_in_combined == report.missing_in_separated == {}


def test_partial_delivery_with_different_transfer_ids():
    scenario, combined = reference()
    scenario = replace(scenario, distances=(*scenario.distances, Distance("B", "O", 1)))
    partial = Plan(
        visits=(Visit("a", "A", pickups=("p", "q")), Visit("b", "B", deliveries=("p", "q"))),
        transfers=(Transfer("p", "AX", "B", 2), Transfer("q", "AX", "B", 1)),
    )
    report = compare_modes(scenario, combined, partial)
    assert report.separated.remaining_shortages == {("B", "X"): 1, ("C", "Y"): 3}
    assert report.missing_in_separated == {("AX", "B"): 1, ("BY", "C"): 3}
    assert report.missing_in_combined == {}
    assert (report.visit_delta, report.distance_delta, report.shortage_delta) == (-1, -8, 4)
    assert report.cost_delta == 34
    reverse = compare_modes(scenario, Plan(), partial)
    assert reverse.missing_in_combined == {("AX", "B"): 3}
    assert reverse.shortage_delta == -3


def test_reject_mixed_visit_in_second_plan():
    scenario, combined = reference()
    with pytest.raises(ValueError, match="mixte"):
        compare_modes(scenario, combined, combined)
