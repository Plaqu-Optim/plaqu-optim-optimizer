import pytest

from examples.reference import reference
from examples.visit_modes import with_intermediate_stop
from plaqu_optim.mode_candidates import feasible_orders, visit_blocks


def test_blocks_preserve_all_operations():
    scenario, plan, _ = with_intermediate_stop()
    blocks = visit_blocks(scenario, plan.transfers, "separated")
    at_b = [v for v in blocks if v.hospital_id == "B"]
    assert len(at_b) == 2 and at_b[0].id != at_b[1].id
    assert at_b[0].deliveries == ("tX",)
    assert at_b[1].pickups == ("tY",)
    assert len(visit_blocks(scenario, plan.transfers, "combined")) == 4


@pytest.mark.parametrize("mode,route,cost", [("combined", "ABDC", 23), ("separated", "ABDBC", 26)])
def test_find_feasible_orders_under_equal_budget(mode, route, cost):
    scenario, original, _ = with_intermediate_stop()
    results = list(feasible_orders(scenario, original.transfers, mode, budget=120))
    assert len(results) == 1
    plan, score = results[0]
    assert "".join(v.hospital_id for v in plan.visits) == route
    assert score.total == cost
    assert plan.transfers == original.transfers


def test_budget_counts_rejected_attempts():
    scenario, plan, _ = with_intermediate_stop()
    assert not list(feasible_orders(scenario, plan.transfers, "separated", budget=1))
    with pytest.raises(ValueError, match="Budget"):
        list(feasible_orders(scenario, plan.transfers, "combined", budget=0))


def test_no_invented_stop_for_reference_transfers():
    scenario, plan = reference()
    assert not list(feasible_orders(scenario, plan.transfers, "separated", budget=24))
    assert next(feasible_orders(scenario, (), "separated", budget=1))[1].total == 80
