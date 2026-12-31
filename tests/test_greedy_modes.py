import pytest

from examples.reference import reference
from examples.visit_modes import with_intermediate_stop
from plaqu_optim.greedy_modes import search_mode
from plaqu_optim.visit_modes import check_visits


def test_two_transfers_can_form_a_loop_when_one_cannot():
    scenario, _ = reference()
    combined = search_mode(scenario, "combined", budget=100)
    separated = search_mode(scenario, "separated", budget=100)
    assert combined.cost.total == 22
    assert combined.cost.remaining_shortages == {("B", "X"): 0, ("C", "Y"): 0}
    assert separated.cost.total == 80
    assert not separated.plan.visits
    assert combined.attempts <= 100 and separated.attempts <= 100


@pytest.mark.parametrize("mode,route,total", [("combined", "ABDC", 23), ("separated", "ABDBC", 26)])
def test_greedy_finds_detour_without_supplied_transfers(mode, route, total):
    scenario, _, _ = with_intermediate_stop()
    result = search_mode(scenario, mode, budget=1000)
    assert result.cost.total == total
    assert "".join(v.hospital_id for v in result.plan.visits) == route
    assert check_visits(scenario, result.plan, mode)[-1].departure == 0
    assert result == search_mode(scenario, mode, budget=1000)


def test_small_budget_stops_before_pair_search():
    result = search_mode(reference()[0], "combined", budget=1)
    assert result.attempts == 1
    assert result.cost.total == 80
    with pytest.raises(ValueError, match="Budget"):
        search_mode(reference()[0], "combined", budget=0)
