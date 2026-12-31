from copy import deepcopy
from dataclasses import replace

import pytest

from examples.reference import reference
from plaqu_optim.models import Distance, Hospital, Lot, Plan
from plaqu_optim.neighborhood import generate_neighbors
from plaqu_optim.validator import validate_plan


def connected():
    scenario, plan = reference()
    nodes = "OABCD"
    return replace(scenario, hospitals=(*scenario.hospitals, Hospital("D")),
                   distances=tuple(Distance(a, b, 1) for a in nodes for b in nodes if a != b)), plan


def stops(plan):
    return "".join(v.hospital_id for v in plan.visits)


def test_reference_filters_invalid_order_without_mutation():
    scenario, plan = reference()
    original = deepcopy((scenario, plan))
    neighbors = list(generate_neighbors(scenario, plan))
    assert neighbors and all(validate_plan(scenario, n.plan).is_valid for n in neighbors)
    assert all(stops(n.plan) != "ACB" for n in neighbors)
    assert (scenario, plan) == original
    # Avec toutes les routes disponibles, seule la précédence bloque A-C-B.
    scenario, plan = connected()
    a, b, c = plan.visits
    bad = replace(plan, visits=(a, c, b))
    assert validate_plan(scenario, bad).violations[0].code == "DELIVERY_BEFORE_PICKUP"
    assert all(stops(n.plan) != "ACB" for n in generate_neighbors(scenario, plan))


def test_remove_and_reinsert_both_operations_with_inverse():
    scenario, plan = connected()
    removal = next(n for n in generate_neighbors(scenario, plan)
                   if n.move.kind == "remove" and stops(n.plan) == "AB")
    assert removal.plan.visits[1].deliveries == ("tX",)
    assert removal.plan.visits[1].pickups == ()
    assert removal.plan.transfers == plan.transfers[:1]
    restored = next(n for n in generate_neighbors(scenario, removal.plan)
                    if n.move == removal.move.inverse)
    assert restored.move.inverse == removal.move
    assert stops(restored.plan) == "ABC"
    assert restored.plan.visits[1].pickups == restored.plan.visits[2].deliveries
    assert restored.plan.transfers[-1].quantity == 3


def test_empty_plan_and_quantity_bounds():
    scenario, _ = connected()
    additions = list(generate_neighbors(scenario, Plan()))
    assert len(additions) == 7
    assert all(n.move.kind == "add" and validate_plan(scenario, n.plan).is_valid for n in additions)
    one = next(n for n in additions if n.plan.transfers[0].quantity == 1)
    neighbors = list(generate_neighbors(scenario, one.plan))
    assert any(n.plan == Plan() for n in neighbors)
    larger = next(n for n in neighbors if n.move.kind == "quantity")
    assert larger.plan.transfers[0].quantity == 2
    assert any(n.move == larger.move.inverse and n.plan == one.plan
               for n in generate_neighbors(scenario, larger.plan))


def test_lot_change_moves_pickup_and_preserves_delivery():
    scenario, plan = connected()
    scenario = replace(scenario, lots=(*scenario.lots,
        Lot("DX", "D", "X", 4, scenario.date), Lot("small", "A", "X", 1, scenario.date)))
    changes = [n for n in generate_neighbors(scenario, plan) if n.move.kind == "lot"]
    assert len(changes) == 1
    changed = changes[0]
    assert stops(changed.plan) == "DBC"
    assert changed.plan.visits[0].pickups == ("tX",)
    assert changed.plan.visits[1:] == plan.visits[1:]
    assert changed.plan.transfers[0].lot_id == "DX"
    assert any(n.move == changed.move.inverse for n in generate_neighbors(scenario, changed.plan))


def test_separated_relocation_is_unique_and_reversible():
    scenario, plan = connected()
    scenario = replace(scenario, lots=(*scenario.lots, Lot("DY", "D", "Y", 3, scenario.date)))
    start = next(n.plan for n in generate_neighbors(scenario, plan)
                 if n.move.kind == "lot" and stops(n.plan) == "ABDC")
    moves = [n for n in generate_neighbors(scenario, start, mode="separated")
             if n.move.kind == "relocate"]
    assert len(moves) == len({n.plan for n in moves})
    assert not any(stops(n.plan) == "ADBC" for n in moves)  # 4 + 3 > capacité
    scenario = replace(scenario, vehicle_capacity=7)
    moves = [n for n in generate_neighbors(scenario, start, mode="separated")
             if n.move.kind == "relocate"]
    assert len(moves) == len({n.plan for n in moves})
    swap = next(n for n in moves if stops(n.plan) == "ADBC")
    assert any(n.move == swap.move.inverse and n.plan == start
               for n in generate_neighbors(scenario, swap.plan, mode="separated"))
    with pytest.raises(ValueError, match="infaisable"):
        list(generate_neighbors(scenario, plan, mode="separated"))


def test_invalid_mode():
    with pytest.raises(ValueError, match="Mode"):
        list(generate_neighbors(*reference(), mode="other"))


def test_separated_addition_requires_an_intermediate_hospital():
    scenario, plan = connected()
    first = next(n.plan for n in generate_neighbors(scenario, plan)
                 if n.move.kind == "remove" and stops(n.plan) == "AB")
    # B-C-A-B est possible, mais A-B-B-C ne sépare pas les deux passages.
    additions = [stops(n.plan) for n in generate_neighbors(scenario, first, mode="separated")
                 if n.move.kind == "add"]
    assert "BCAB" in additions and "ABBC" not in additions
    scenario = replace(scenario, lots=(*scenario.lots, Lot("DY", "D", "Y", 1, scenario.date)))
    via_d = next(n.plan for n in generate_neighbors(scenario, first, mode="separated")
                 if stops(n.plan) == "ABDC")
    neighbors = list(generate_neighbors(scenario, via_d, mode="separated"))
    detours = [n.plan for n in neighbors if stops(n.plan) == "ABDBC"]
    assert {p.transfers[-1].quantity for p in detours} == {1, 2}
    for p in detours:
        assert p.visits[1].deliveries and not p.visits[1].pickups
        assert p.visits[3].pickups and not p.visits[3].deliveries
        assert validate_plan(scenario, p, allow_repeated_visits=True).is_valid
    assert not any("BB" in stops(n.plan) for n in neighbors)


def test_equivalent_removals_and_quantities_are_deduplicated():
    scenario, plan = connected()
    a, b, _ = plan.visits
    t = replace(plan.transfers[0], id="t1", quantity=1)
    twin = replace(t, id="t2")
    ids = (t.id, twin.id)
    split = Plan((replace(a, pickups=ids), replace(b, deliveries=ids, pickups=())), (t, twin))
    neighbors = list(generate_neighbors(scenario, split))
    assert sum(n.move.kind == "remove" for n in neighbors) == 1
    assert sum(n.move.kind == "quantity" for n in neighbors) == 1
    assert all(validate_plan(scenario, n.plan).is_valid for n in neighbors)
    assert any(n.plan.transfers[-1].id == "t3" for n in neighbors)
