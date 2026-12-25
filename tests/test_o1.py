from dataclasses import replace
from datetime import timedelta
import pytest
from examples.reference import reference
from plaqu_optim.cost import evaluate_plan
from plaqu_optim.models import CostParameters, Demand, Lot, Plan, Transfer
from plaqu_optim.stock import prepare_stock


def test_reference_and_empty():
    scenario, plan = reference()
    score = evaluate_plan(scenario, plan)
    assert (score.distance_km, score.transport, score.shortage, score.expiration, score.total) == (20, 20, 0, 2, 22)
    assert score.expired_by_lot == {"AX": 1, "BY": 0}
    empty = evaluate_plan(scenario, Plan())
    assert (empty.distance_km, empty.shortage, empty.expiration, empty.total) == (0, 70, 10, 80)


def test_fefo_validity_and_categories():
    scenario, _ = reference()
    day = scenario.date
    scenario = replace(scenario, lots=(
        Lot("old", "A", "X", 9, day - timedelta(days=1)),
        Lot("later", "A", "X", 4, day + timedelta(days=2)),
        Lot("now", "A", "X", 3, day),
        Lot("other", "A", "Y", 5, day),
    ), demands=(Demand("A", "X", 5), Demand("B", "X", 4)))
    balance = prepare_stock(scenario)
    assert balance.consumed_by_lot == {"old": 0, "later": 2, "now": 3, "other": 0}
    assert balance.surplus_by_lot == {"old": 0, "later": 2, "now": 0, "other": 5}
    assert balance.deficits == {("A", "X"): 0, ("B", "X"): 4}


def test_partial_delivery_and_no_mutation():
    scenario, plan = reference()
    partial = replace(plan, transfers=(Transfer("tX", "AX", "B", 2),))
    result = evaluate_plan(scenario, partial)
    assert result.total == 20 + 50 + 6
    assert result.remaining_shortages == {("B", "X"): 2, ("C", "Y"): 3}
    assert evaluate_plan(scenario, plan).total == 22
    assert scenario.lots[0].quantity == 5


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_invalid_quantities(value):
    scenario, _ = reference()
    with pytest.raises(ValueError):
        replace(scenario.lots[0], quantity=value)


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_invalid_weights(value):
    with pytest.raises(ValueError):
        CostParameters(per_km=value)


def test_duplicate_identifiers_and_demands():
    scenario, plan = reference()
    with pytest.raises(ValueError):
        replace(scenario, lots=scenario.lots + scenario.lots[:1])
    with pytest.raises(ValueError):
        replace(plan, visits=plan.visits + plan.visits[:1])
    with pytest.raises(ValueError):
        replace(scenario, demands=scenario.demands + scenario.demands[:1])


def test_missing_route_and_excess_allocation():
    scenario, plan = reference()
    with pytest.raises(ValueError):
        evaluate_plan(replace(scenario, distances=scenario.distances[:-1]), plan)
    with pytest.raises(ValueError):
        evaluate_plan(scenario, replace(plan, transfers=(Transfer("t", "AX", "B", 5),)))
    with pytest.raises(ValueError):
        evaluate_plan(scenario, replace(plan, transfers=(Transfer("t", "BY", "B", 1),)))


def test_zero_penalties_and_no_stock():
    scenario, _ = reference()
    assert evaluate_plan(replace(scenario, costs=CostParameters(0, 0, 0)), Plan()).total == 0
    result = evaluate_plan(replace(scenario, lots=()), Plan())
    assert result.total == 70 and result.expired_by_lot == {}
