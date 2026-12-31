from dataclasses import replace
from datetime import timedelta

import unittest

from examples.reference import reference
from plaqu_optim.cost import evaluate_plan
from plaqu_optim.models import Demand, Distance, Plan, Transfer, Visit
from plaqu_optim.validator import VisitLoad, validate_plan


def complete_distances(scenario):
    """Isoler les règles de charge et d'ordre des interdictions de trajet."""
    nodes = [scenario.depot_id, *(h.id for h in scenario.hospitals)]
    return replace(scenario, distances=tuple(
        Distance(a, b, 1) for a in nodes for b in nodes if a != b
    ))


def assert_refused(scenario, plan, code, *, visit_id=None, transfer_id=None):
    result = validate_plan(scenario, plan)
    assert not result.is_valid
    assert len(result.violations) == 1
    violation = result.violations[0]
    assert violation.code == code
    assert violation.message
    if visit_id is not None:
        assert violation.visit_id == visit_id
    if transfer_id is not None:
        assert violation.transfer_id == transfer_id
    return result


def test_reference_double_operation_and_cost():
    scenario, plan = reference()
    result = validate_plan(scenario, plan)
    assert result.is_valid and not result.violations
    assert result.loads == (
        VisitLoad("vA", "A", 0, 0, 4),
        VisitLoad("vB", "B", 4, 0, 3),
        VisitLoad("vC", "C", 3, 0, 0),
    )
    assert evaluate_plan(scenario, plan).total == 22
    assert validate_plan(scenario, plan) == result


def test_empty_plan_is_feasible_even_with_deficits():
    scenario, _ = reference()
    result = validate_plan(scenario, Plan())
    assert result.is_valid and result.loads == ()
    assert evaluate_plan(scenario, Plan()).total == 80


def test_partial_plan_is_feasible():
    scenario, _ = reference()
    scenario = replace(scenario, distances=scenario.distances + (Distance("B", "O", 7),))
    plan = Plan(
        visits=(Visit("vA", "A", pickups=("t",)), Visit("vB", "B", deliveries=("t",))),
        transfers=(Transfer("t", "AX", "B", 2),),
    )
    result = validate_plan(scenario, plan)
    assert result.is_valid
    assert result.loads == (VisitLoad("vA", "A", 0, 0, 2), VisitLoad("vB", "B", 2, 0, 0))
    assert evaluate_plan(scenario, plan).remaining_shortages == {("B", "X"): 2, ("C", "Y"): 3}


def test_delivery_before_pickup():
    scenario, plan = reference()
    scenario = complete_distances(scenario)
    plan = replace(plan, visits=(plan.visits[1], plan.visits[0], plan.visits[2]))
    assert_refused(scenario, plan, "DELIVERY_BEFORE_PICKUP", visit_id="vB", transfer_id="tX")


def test_capacity_exceeded():
    scenario, plan = reference()
    result = assert_refused(replace(scenario, vehicle_capacity=3), plan, "CAPACITY_EXCEEDED", visit_id="vA", transfer_id="tX")
    assert result.loads == ()


def test_multiple_pickups_capacity_cumulative():
    scenario, _ = reference()
    scenario = replace(scenario, lots=(replace(scenario.lots[0], quantity=6),),
                       demands=(Demand("B", "X", 3), Demand("C", "X", 3)))
    plan = Plan(
        visits=(Visit("a", "A", pickups=("x1", "x2")), Visit("b", "B", deliveries=("x1",)), Visit("c", "C", deliveries=("x2",))),
        transfers=(Transfer("x1", "AX", "B", 3), Transfer("x2", "AX", "C", 3)),
    )
    assert_refused(scenario, plan, "CAPACITY_EXCEEDED", visit_id="a", transfer_id="x2")


def test_invalid_allocations():
    scenario, _ = reference()
    for transfer, code in (
        (Transfer("t", "inconnu", "B", 1), "UNKNOWN_LOT"),
        (Transfer("t", "AX", "inconnu", 1), "UNKNOWN_DESTINATION"),
        (Transfer("t", "AX", "A", 1), "SAME_ORIGIN_DESTINATION"),
        (Transfer("t", "AX", "C", 1), "INCOMPATIBLE_CATEGORY"),
        (Transfer("t", "AX", "B", 6), "INSUFFICIENT_SURPLUS"),
        (Transfer("t", "AX", "B", 5), "EXCESS_DELIVERY"),
    ):
        assert_refused(scenario, Plan(transfers=(transfer,)), code, transfer_id="t")


def test_expired_lot_and_reservation_fefo():
    scenario, plan = reference()
    expired = replace(scenario.lots[0], expires_on=scenario.date - timedelta(days=1))
    assert_refused(replace(scenario, lots=(expired, scenario.lots[1])), plan, "EXPIRED_LOT", transfer_id="tX")
    local = replace(scenario, demands=scenario.demands + (Demand("A", "X", 2),))
    assert_refused(local, plan, "INSUFFICIENT_SURPLUS", transfer_id="tX")


def test_allocations_cumulative_surplus_and_deficit():
    scenario, _ = reference()
    shared = replace(scenario, demands=(Demand("B", "X", 4), Demand("C", "X", 4)))
    transfers = (Transfer("x1", "AX", "B", 3), Transfer("x2", "AX", "C", 3))
    assert_refused(shared, Plan(transfers=transfers), "INSUFFICIENT_SURPLUS", transfer_id="x2")
    transfers = (Transfer("x1", "AX", "B", 2), Transfer("x2", "AX", "B", 3))
    assert_refused(scenario, Plan(transfers=transfers), "EXCESS_DELIVERY", transfer_id="x2")


def test_invalid_visit_operations():
    scenario, plan = reference()
    for visit_index, field, ops, code, tid in (
        (0, "pickups", ("absent",), "UNKNOWN_TRANSFER", "absent"),
        (0, "pickups", ("tY",), "WRONG_PICKUP_SITE", "tY"),
        (0, "pickups", ("tX", "tX"), "DUPLICATE_PICKUP", "tX"),
        (1, "deliveries", ("tY",), "WRONG_DELIVERY_SITE", "tY"),
        (1, "deliveries", ("tX", "tX"), "DUPLICATE_DELIVERY", "tX"),
        (1, "deliveries", ("absent",), "UNKNOWN_TRANSFER", "absent"),
    ):
        visits = list(plan.visits)
        visits[visit_index] = replace(visits[visit_index], **{field: ops})
        assert_refused(scenario, replace(plan, visits=tuple(visits)), code, visit_id=visits[visit_index].id, transfer_id=tid)


def test_missing_pickup_and_nonempty_return():
    scenario, plan = reference()
    assert_refused(scenario, Plan(transfers=plan.transfers), "MISSING_PICKUP", transfer_id="tX")
    no_delivery = replace(plan, visits=plan.visits[:2] + (replace(plan.visits[2], deliveries=()),))
    result = assert_refused(scenario, no_delivery, "NONEMPTY_RETURN", transfer_id="tY")
    assert result.loads[-1].departure == 3


def test_unknown_hospital_and_forbidden_directed_edges():
    scenario, plan = reference()
    bad = replace(plan, visits=(replace(plan.visits[0], hospital_id="inconnu"),) + plan.visits[1:])
    assert_refused(scenario, bad, "UNKNOWN_HOSPITAL", visit_id="vA")
    # La présence de la liaison inverse ne rend pas le trajet autorisé.
    reversed_first = replace(scenario, distances=(Distance("A", "O", 8),) + scenario.distances[1:])
    assert_refused(reversed_first, plan, "FORBIDDEN_EDGE", visit_id="vA")
    assert_refused(replace(scenario, distances=scenario.distances[:-1]), plan, "FORBIDDEN_EDGE", visit_id="vC")


def test_repeated_visits_default_and_explicit_opt_in():
    scenario, plan = reference()
    scenario = replace(complete_distances(scenario), vehicle_capacity=7)
    visits = (
        Visit("vB1", "B", pickups=("tY",)),
        Visit("vA", "A", pickups=("tX",)),
        Visit("vB2", "B", deliveries=("tX",)),
        Visit("vC", "C", deliveries=("tY",)),
    )
    plan = replace(plan, visits=visits)
    assert_refused(scenario, plan, "REPEATED_VISIT", visit_id="vB2")
    allowed = validate_plan(scenario, plan, allow_repeated_visits=True)
    assert allowed.is_valid
    assert allowed.loads == (
        VisitLoad("vB1", "B", 0, 0, 3), VisitLoad("vA", "A", 3, 3, 7),
        VisitLoad("vB2", "B", 7, 3, 3), VisitLoad("vC", "C", 3, 0, 0),
    )


def test_validation_does_not_mutate_inputs():
    scenario, plan = reference()
    before = reference()
    validate_plan(scenario, plan)
    assert (scenario, plan) == before


def load_tests(loader, tests, pattern):
    """Permet aussi d'exécuter O2 avec unittest, sans installer pytest."""
    return unittest.TestSuite(
        unittest.FunctionTestCase(function)
        for name, function in globals().items()
        if name.startswith("test_") and callable(function)
    )
