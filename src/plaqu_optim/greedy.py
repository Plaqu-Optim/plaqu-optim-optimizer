"""O3 — Insertion gloutonne fondée sur O1 (modèle) et O2 (faisabilité, coût)."""
from dataclasses import dataclass, replace
from datetime import date
from typing import Callable, Iterable

from .compatibility import is_compatible
from .cost import CostBreakdown, evaluate_plan
from .models import Plan as OfficialPlan
from .models import Scenario as OfficialScenario
from .models import Transfer as OfficialTransfer
from .models import Visit as OfficialVisit
from .stock import prepare_stock
from .validator import ValidationResult, validate_plan


@dataclass(frozen=True)
class Candidate:
    lot_id: str
    origin: str
    destination: str
    category: str
    expires_on: date
    max_quantity: int


@dataclass(frozen=True)
class Transfer:
    id: str
    lot_id: str
    origin: str
    destination: str
    category: str
    quantity: int


@dataclass(frozen=True)
class Visit:
    hospital: str
    deliveries: tuple[str, ...] = ()
    pickups: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plan:
    visits: tuple[Visit, ...] = ()
    transfers: tuple[Transfer, ...] = ()


@dataclass(frozen=True)
class GreedyResult:
    plan: Plan
    cost: float
    cost_history: tuple[float, ...]


@dataclass(frozen=True)
class OfficialGreedyResult:
    plan: OfficialPlan
    validation: ValidationResult
    breakdown: CostBreakdown
    cost_history: tuple[float, ...]


def visit_options(visits: tuple[Visit, ...], hospital: str, transfer_id: str,
                  kind: str, first: int):
    for index in range(first, len(visits)):
        visit = visits[index]
        if visit.hospital == hospital:
            updated = replace(visit, **{kind: (*getattr(visit, kind), transfer_id)})
            yield visits[:index] + (updated,) + visits[index + 1:], index
    for index in range(first, len(visits) + 1):
        new_visit = Visit(hospital, **{kind: (transfer_id,)})
        yield visits[:index] + (new_visit,) + visits[index:], index


def insertions(plan: Plan, candidate: Candidate):
    transfer_id = f"T{len(plan.transfers) + 1}"
    for quantity in range(candidate.max_quantity, 0, -1):
        transfer = Transfer(transfer_id, candidate.lot_id, candidate.origin,
                            candidate.destination, candidate.category, quantity)
        for visits, pickup_index in visit_options(
            plan.visits, candidate.origin, transfer_id, "pickups", 0
        ):
            for updated, _ in visit_options(
                visits, candidate.destination, transfer_id, "deliveries", pickup_index + 1
            ):
                yield Plan(updated, (*plan.transfers, transfer))


def build_greedy(
    candidates_for: Callable[[Plan], Iterable[Candidate]],
    is_feasible: Callable[[Plan], bool],
    cost_of: Callable[[Plan], float],
) -> GreedyResult:
    current = Plan()
    if not is_feasible(current):
        raise ValueError("Le plan vide doit être faisable")
    cost = cost_of(current)
    history = [cost]
    while True:
        best_plan, best_cost = None, cost
        candidates = sorted(candidates_for(current), key=lambda c: (
            c.expires_on, c.lot_id, c.origin, c.destination, c.category
        ))
        seen = set()
        for candidate in candidates:
            if candidate.origin == candidate.destination or candidate.max_quantity <= 0:
                continue
            for trial in insertions(current, candidate):
                if trial in seen:
                    continue
                seen.add(trial)
                if not is_feasible(trial):
                    continue
                value = cost_of(trial)
                if value < best_cost - 1e-9:
                    best_plan, best_cost = trial, value
        if best_plan is None:
            return GreedyResult(current, cost, tuple(history))
        current, cost = best_plan, best_cost
        history.append(cost)


def to_official_plan(plan: Plan, lot_categories: dict[str, str] | None = None) -> OfficialPlan:
    visits = tuple(
        OfficialVisit(f"v{index + 1}", visit.hospital, visit.deliveries, visit.pickups)
        for index, visit in enumerate(plan.visits)
    )
    transfers = tuple(
        OfficialTransfer(
            transfer.id,
            transfer.lot_id,
            transfer.destination,
            transfer.quantity,
            target_category=(
                transfer.category
                if lot_categories is not None and lot_categories.get(transfer.lot_id) != transfer.category
                else None
            ),
        )
        for transfer in plan.transfers
    )
    return OfficialPlan(visits, transfers)


def candidates_from_scenario(scenario: OfficialScenario):
    balance = prepare_stock(scenario)
    for (hospital, category), deficit in sorted(balance.deficits.items()):
        if deficit <= 0:
            continue
        for lot in scenario.lots:
            if not is_compatible(lot.category, category) or lot.hospital_id == hospital:
                continue
            quantity = min(deficit, balance.surplus_by_lot[lot.id], scenario.vehicle_capacity)
            if quantity > 0:
                yield Candidate(lot.id, lot.hospital_id, hospital, category, lot.expires_on, quantity)


def greedy_plan(scenario: OfficialScenario, candidates_for=None) -> OfficialGreedyResult:
    supply = candidates_for if candidates_for is not None else (lambda _: candidates_from_scenario(scenario))
    lot_categories = {lot.id: lot.category for lot in scenario.lots}

    def is_feasible(plan: Plan) -> bool:
        return validate_plan(scenario, to_official_plan(plan, lot_categories)).is_valid

    def cost_of(plan: Plan) -> float:
        return evaluate_plan(scenario, to_official_plan(plan, lot_categories)).total

    result = build_greedy(supply, is_feasible, cost_of)
    official_plan = to_official_plan(result.plan, lot_categories)
    return OfficialGreedyResult(
        plan=official_plan,
        validation=validate_plan(scenario, official_plan),
        breakdown=evaluate_plan(scenario, official_plan),
        cost_history=result.cost_history,
    )
