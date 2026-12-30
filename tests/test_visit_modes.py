from dataclasses import replace

import pytest

from examples.reference import reference
from plaqu_optim.models import Plan, Visit
from plaqu_optim.visit_modes import VisitLoad, VisitMode, check_visits


def test_combined_unloads_before_pickup():
    scenario, plan = reference()
    assert check_visits(scenario, plan, VisitMode.COMBINED) == (
        VisitLoad("vA", 0, 0, 4), VisitLoad("vB", 4, 0, 3), VisitLoad("vC", 3, 0, 0),
    )


@pytest.mark.parametrize("mode", list(VisitMode))
def test_no_sharing(mode):
    assert check_visits(reference()[0], Plan(), mode) == ()


def test_separation_needs_a_real_intermediate_stop():
    scenario, plan = reference()
    with pytest.raises(ValueError, match="mixte"):
        check_visits(scenario, plan, "separated")
    a, b, c = plan.visits
    adjacent = replace(plan, visits=(
        a, replace(b, pickups=()), replace(b, id="b2", deliveries=()), c,
    ))
    with pytest.raises(ValueError, match="intermédiaire"):
        check_visits(scenario, adjacent, "separated")
    with pytest.raises(ValueError, match="répétée"):
        check_visits(scenario, adjacent, "combined")


def test_capacity_and_transfer_order():
    scenario, plan = reference()
    with pytest.raises(ValueError, match="Capacité"):
        check_visits(replace(scenario, vehicle_capacity=3), plan, "combined")
    a, b, c = plan.visits
    with pytest.raises(ValueError, match="préalable"):
        check_visits(scenario, replace(plan, visits=(a, c, b)), "combined")
    with pytest.raises(ValueError, match="sans livraison"):
        check_visits(scenario, replace(plan, visits=(a, b)), "combined")


@pytest.mark.parametrize("first,reason", [
    (Visit("a", "A"), "sans opération"),
    (Visit("a", "A", pickups=("tX", "tX")), "répétée"),
    (Visit("a", "A", pickups=("tY",)), "Origine"),
])
def test_invalid_operations(first, reason):
    scenario, plan = reference()
    with pytest.raises(ValueError, match=reason):
        check_visits(scenario, replace(plan, visits=(first, *plan.visits[1:])), "combined")
