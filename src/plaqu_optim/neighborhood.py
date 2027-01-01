"""O4 : voisins faisables et clés réversibles pour la recherche tabou."""
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import count
from typing import Literal

from .compatibility import is_compatible
from .models import Plan, Scenario, Transfer, Visit
from .stock import prepare_stock
from .validator import validate_plan


@dataclass(frozen=True)
class Move:
    kind: Literal["add", "remove", "quantity", "lot", "relocate"]
    before: tuple
    after: tuple

    @property
    def inverse(self) -> "Move":
        kind = {"add": "remove", "remove": "add"}.get(self.kind, self.kind)
        return Move(kind, self.after, self.before)


@dataclass(frozen=True)
class Neighbor:
    plan: Plan
    move: Move


def _key(t: Transfer) -> tuple:
    # Les identifiants techniques peuvent changer après suppression et réinsertion.
    if t.target_category is not None:
        return t.lot_id, t.destination_id, t.quantity, t.target_category
    return t.lot_id, t.destination_id, t.quantity


def _fresh(prefix: str, used: set[str]) -> str:
    return next(f"{prefix}{i}" for i in count(1) if f"{prefix}{i}" not in used)


def _detach(visits: tuple[Visit, ...], tid: str, *, pickup_only=False) -> tuple[Visit, ...]:
    kept = []
    for v in visits:
        pickups = tuple(x for x in v.pickups if x != tid)
        deliveries = v.deliveries if pickup_only else tuple(x for x in v.deliveries if x != tid)
        if pickups or deliveries:
            kept.append(replace(v, pickups=pickups, deliveries=deliveries))
    return tuple(kept)


def _attach(visits: tuple[Visit, ...], site: str, tid: str, field: str, separated: bool):
    """Réutiliser le passage compatible ou essayer chaque position d'un nouveau passage."""
    for i, visit in enumerate(visits):
        if visit.hospital_id == site and (not separated or getattr(visit, field)):
            updated = replace(visit, **{field: (*getattr(visit, field), tid)})
            yield visits[:i] + (updated,) + visits[i + 1:]
            return
    new = Visit(_fresh("v", {v.id for v in visits}), site, **{field: (tid,)})
    for i in range(len(visits) + 1):
        yield visits[:i] + (new,) + visits[i:]


def _edits(scenario: Scenario, plan: Plan, separated: bool) -> Iterator[Neighbor]:
    lots = {lot.id: lot for lot in scenario.lots}
    for i, t in enumerate(plan.transfers):
        others = plan.transfers[:i] + plan.transfers[i + 1:]
        yield Neighbor(Plan(_detach(plan.visits, t.id), others), Move("remove", _key(t), ()))
        for quantity in (t.quantity - 1, t.quantity + 1):
            if 1 <= quantity <= scenario.vehicle_capacity:
                changed = replace(t, quantity=quantity)
                transfers = plan.transfers[:i] + (changed,) + plan.transfers[i + 1:]
                yield Neighbor(Plan(plan.visits, transfers), Move("quantity", _key(t), _key(changed)))

        origin = lots[t.lot_id]
        target = t.target_category or origin.category
        for lot in scenario.lots:
            if lot == origin or not is_compatible(lot.category, target) or lot.hospital_id == t.destination_id:
                continue
            new_target = None if lot.category == target else target
            changed = replace(t, lot_id=lot.id, target_category=new_target)
            transfers = plan.transfers[:i] + (changed,) + plan.transfers[i + 1:]
            move = Move("lot", _key(t), _key(changed))
            if lot.hospital_id == origin.hospital_id:
                yield Neighbor(Plan(plan.visits, transfers), move)
            else:
                rest = _detach(plan.visits, t.id, pickup_only=True)
                for visits in _attach(rest, lot.hospital_id, t.id, "pickups", separated):
                    yield Neighbor(Plan(visits, transfers), move)


def _order(plan: Plan) -> tuple:
    return tuple((v.hospital_id, bool(v.deliveries), bool(v.pickups)) for v in plan.visits)


def _relocations(plan: Plan) -> Iterator[Neighbor]:
    before = _order(plan)
    for i, visit in enumerate(plan.visits):
        rest = plan.visits[:i] + plan.visits[i + 1:]
        for j in range(len(plan.visits)):
            if j == i:
                continue
            trial = Plan(rest[:j] + (visit,) + rest[j:], plan.transfers)
            yield Neighbor(trial, Move("relocate", before, _order(trial)))


def _feasible(scenario: Scenario, plan: Plan, separated: bool) -> bool:
    if any(not v.pickups and not v.deliveries for v in plan.visits):
        return False
    if separated:
        seen = set()
        previous = None
        for v in plan.visits:
            key = (v.hospital_id, bool(v.pickups))
            if v.hospital_id == previous or (v.deliveries and v.pickups) or key in seen:
                return False
            seen.add(key)
            previous = v.hospital_id
    return validate_plan(scenario, plan, allow_repeated_visits=separated).is_valid


def _additions(scenario: Scenario, plan: Plan, separated: bool) -> Iterator[Neighbor]:
    stock = prepare_stock(scenario)
    lots = {lot.id: lot for lot in scenario.lots}
    for t in plan.transfers:
        stock.surplus_by_lot[t.lot_id] -= t.quantity
        target = t.target_category or lots[t.lot_id].category
        stock.deficits[t.destination_id, target] -= t.quantity
    tid = _fresh("t", {t.id for t in plan.transfers})
    for lot in scenario.lots:
        for (site, category), need in stock.deficits.items():
            if site == lot.hospital_id or not is_compatible(lot.category, category):
                continue
            limit = min(stock.surplus_by_lot[lot.id], need, scenario.vehicle_capacity)
            target_category = None if lot.category == category else category
            for quantity in range(limit, 0, -1):
                transfer = Transfer(tid, lot.id, site, quantity, target_category=target_category)
                for partial in _attach(plan.visits, lot.hospital_id, tid, "pickups", separated):
                    for visits in _attach(partial, site, tid, "deliveries", separated):
                        trial = Plan(visits, (*plan.transfers, transfer))
                        yield Neighbor(trial, Move("add", (), _key(transfer)))


def _signature(plan: Plan) -> tuple:
    transfers = {t.id: _key(t) for t in plan.transfers}
    return tuple((v.hospital_id, tuple(sorted(transfers[x] for x in v.deliveries)),
                  tuple(sorted(transfers[x] for x in v.pickups))) for v in plan.visits)


def generate_neighbors(
    scenario: Scenario, plan: Plan, *, mode: Literal["combined", "separated"] = "combined",
) -> Iterator[Neighbor]:
    """Énumérer les voisins distincts validés par O2, sans filtrer sur le coût."""
    if mode not in ("combined", "separated"):
        raise ValueError("Mode de visite inconnu")
    separated = mode == "separated"
    if not _feasible(scenario, plan, separated):
        raise ValueError("Plan courant infaisable")
    seen = {_signature(plan)}
    for candidates in (_edits(scenario, plan, separated), _relocations(plan),
                       _additions(scenario, plan, separated)):
        for neighbor in candidates:
            signature = _signature(neighbor.plan)
            if signature not in seen and _feasible(scenario, neighbor.plan, separated):
                seen.add(signature)
                yield neighbor
