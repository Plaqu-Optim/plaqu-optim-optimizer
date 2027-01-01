"""O8 : énumération exacte sur petites instances et calcul d'écart à l'optimum."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from math import isfinite
from typing import Literal

from .compatibility import is_compatible
from .cost import CostBreakdown, evaluate_plan
from .models import Plan, Scenario, Transfer, Visit
from .neighborhood import generate_neighbors
from .stock import prepare_stock
from .tabu import NeighborCandidate, NeighborGenerator, tabu_search
from .validator import validate_plan

QuantitiesMode = Literal["fixed", "optimized"]


@dataclass(frozen=True)
class ExactResult:
    """Résultat optimal obtenu par énumération complète du périmètre retenu."""

    instance_name: str
    quantities_mode: QuantitiesMode
    best_plan: Plan
    optimal_cost: float
    optimal_breakdown: CostBreakdown
    evaluated_plans: int
    feasible_plans: int


@dataclass(frozen=True)
class OptimalityGap:
    """Comparaison entre la référence exacte et une solution de recherche tabou."""

    instance_name: str
    quantities_mode: QuantitiesMode
    exact_cost: float
    tabu_cost: float
    absolute_gap: float
    relative_gap_percent: float | None
    exact_plan: Plan
    tabu_plan: Plan
    evaluated_plans: int
    feasible_plans: int


def _build_route_plan(
    route_hospitals: tuple[str, ...],
    transfers: tuple[Transfer, ...],
    lot_origins: dict[str, str],
) -> Plan:
    deliveries_by_hospital: dict[str, list[str]] = {hid: [] for hid in route_hospitals}
    pickups_by_hospital: dict[str, list[str]] = {hid: [] for hid in route_hospitals}
    for transfer in transfers:
        pickups_by_hospital[lot_origins[transfer.lot_id]].append(transfer.id)
        deliveries_by_hospital[transfer.destination_id].append(transfer.id)
    visits = tuple(
        Visit(
            id=f"v{index + 1}",
            hospital_id=hid,
            deliveries=tuple(deliveries_by_hospital[hid]),
            pickups=tuple(pickups_by_hospital[hid]),
        )
        for index, hid in enumerate(route_hospitals)
    )
    return Plan(visits=visits, transfers=transfers)


def _search_routes_for_transfers(
    scenario: Scenario,
    transfers: tuple[Transfer, ...],
) -> tuple[Plan | None, CostBreakdown | None, int, int]:
    """Tester toutes les permutations des hôpitaux impliqués dans ``transfers``."""
    if not transfers:
        empty = Plan()
        validation = validate_plan(scenario, empty)
        if not validation.is_valid:
            return None, None, 1, 0
        return empty, evaluate_plan(scenario, empty), 1, 1

    lots = {lot.id: lot for lot in scenario.lots}
    lot_origins: dict[str, str] = {}
    active_hospitals: set[str] = set()
    for transfer in transfers:
        lot = lots.get(transfer.lot_id)
        if lot is None:
            return None, None, 0, 0
        lot_origins[transfer.lot_id] = lot.hospital_id
        active_hospitals.add(lot.hospital_id)
        active_hospitals.add(transfer.destination_id)

    best_plan: Plan | None = None
    best_breakdown: CostBreakdown | None = None
    evaluated = 0
    feasible = 0

    for order in permutations(sorted(active_hospitals)):
        evaluated += 1
        candidate = _build_route_plan(order, transfers, lot_origins)
        if not validate_plan(scenario, candidate).is_valid:
            continue
        feasible += 1
        breakdown = evaluate_plan(scenario, candidate)
        if best_breakdown is None or breakdown.total < best_breakdown.total - 1e-9:
            best_plan = candidate
            best_breakdown = breakdown

    return best_plan, best_breakdown, evaluated, feasible


def enumerate_exact_routes(
    scenario: Scenario,
    transfers: tuple[Transfer, ...],
    *,
    instance_name: str = "custom",
) -> ExactResult:
    """Énumérer toutes les tournées faisables pour des transferts (quantités) fixés.

    Périmètre : chaque hôpital impliqué dans les transferts est visité au plus une
    fois (mode de base O2). Seuls les plans validés par O2 sont évalués par O1.
    """
    best_plan, best_breakdown, evaluated, feasible = _search_routes_for_transfers(
        scenario, transfers
    )
    if best_plan is None or best_breakdown is None:
        raise ValueError("Aucune tournée faisable pour les transferts fixés")
    return ExactResult(
        instance_name=instance_name,
        quantities_mode="fixed",
        best_plan=best_plan,
        optimal_cost=best_breakdown.total,
        optimal_breakdown=best_breakdown,
        evaluated_plans=evaluated,
        feasible_plans=feasible,
    )


def _iter_allocations(
    scenario: Scenario,
    max_transfers: int | None,
):
    stock = prepare_stock(scenario)
    lots = {lot.id: lot for lot in scenario.lots}
    remaining_surplus = dict(stock.surplus_by_lot)
    remaining_deficit = dict(stock.deficits)

    pairs: list[tuple[str, str, str, int]] = []
    for (destination_id, category), deficit in sorted(remaining_deficit.items()):
        if deficit <= 0:
            continue
        for lot in sorted(scenario.lots, key=lambda item: item.id):
            if not is_compatible(lot.category, category) or lot.hospital_id == destination_id:
                continue
            if lot.expires_on < scenario.date:
                continue
            cap = min(remaining_surplus[lot.id], deficit, scenario.vehicle_capacity)
            if cap > 0:
                pairs.append((lot.id, destination_id, category, cap))

    chosen: list[Transfer] = []

    def backtrack(index: int):
        if index == len(pairs):
            yield tuple(chosen)
            return

        # Option 0 : ne pas effectuer ce transfert.
        yield from backtrack(index + 1)

        if max_transfers is not None and len(chosen) >= max_transfers:
            return

        lot_id, destination_id, category, _ = pairs[index]
        key = (destination_id, category)
        upper = min(
            remaining_surplus[lot_id],
            remaining_deficit[key],
            scenario.vehicle_capacity,
        )
        target_category = None if lots[lot_id].category == category else category
        for qty in range(1, upper + 1):
            remaining_surplus[lot_id] -= qty
            remaining_deficit[key] -= qty
            chosen.append(Transfer(f"t{len(chosen) + 1}", lot_id, destination_id, qty, target_category=target_category))
            yield from backtrack(index + 1)
            chosen.pop()
            remaining_surplus[lot_id] += qty
            remaining_deficit[key] += qty

    yield from backtrack(0)


def enumerate_exact_plans(
    scenario: Scenario,
    *,
    instance_name: str = "custom",
    max_transfers: int | None = None,
) -> ExactResult:
    """Énumérer tous les plans (quantités entières + tournées) d'une petite instance.

    Périmètre : chaque hôpital impliqué est visité au plus une fois (mode de base
    O2), pas de visite vide intermédiaire, et validation stricte par O2 avant coût O1.
    ``max_transfers`` permet de borner le nombre de transferts si nécessaire.
    """
    if max_transfers is not None and (type(max_transfers) is not int or max_transfers < 0):
        raise ValueError("max_transfers doit être un entier positif ou nul")

    best_plan: Plan | None = None
    best_breakdown: CostBreakdown | None = None
    total_evaluated = 0
    total_feasible = 0

    for transfers in _iter_allocations(scenario, max_transfers):
        plan, breakdown, evaluated, feasible = _search_routes_for_transfers(
            scenario, transfers
        )
        total_evaluated += evaluated
        total_feasible += feasible
        if breakdown is None or plan is None:
            continue
        if best_breakdown is None or breakdown.total < best_breakdown.total - 1e-9:
            best_plan = plan
            best_breakdown = breakdown

    if best_plan is None or best_breakdown is None:
        raise ValueError("Aucun plan faisable trouvé")

    return ExactResult(
        instance_name=instance_name,
        quantities_mode="optimized",
        best_plan=best_plan,
        optimal_cost=best_breakdown.total,
        optimal_breakdown=best_breakdown,
        evaluated_plans=total_evaluated,
        feasible_plans=total_feasible,
    )


def compute_optimality_gap(
    exact: ExactResult,
    tabu_cost: float,
    tabu_plan: Plan,
) -> OptimalityGap:
    """Calculer l'écart absolu et relatif (%) entre le coût tabou et l'optimum exact."""
    if isinstance(tabu_cost, bool) or not isinstance(tabu_cost, (int, float)) or not isfinite(tabu_cost):
        raise ValueError("tabu_cost doit être un nombre fini")
    absolute_gap = float(tabu_cost) - exact.optimal_cost
    relative_gap_percent = (
        (absolute_gap / exact.optimal_cost) * 100.0
        if exact.optimal_cost > 0
        else None
    )
    return OptimalityGap(
        instance_name=exact.instance_name,
        quantities_mode=exact.quantities_mode,
        exact_cost=exact.optimal_cost,
        tabu_cost=float(tabu_cost),
        absolute_gap=absolute_gap,
        relative_gap_percent=relative_gap_percent,
        exact_plan=exact.best_plan,
        tabu_plan=tabu_plan,
        evaluated_plans=exact.evaluated_plans,
        feasible_plans=exact.feasible_plans,
    )


def fixed_route_neighbor_generator(
    scenario: Scenario,
    *,
    mode: Literal["combined", "separated"] = "combined",
) -> NeighborGenerator:
    """Restreindre O4 aux déplacements de visites afin de conserver les quantités fixées."""

    def _generate(current_plan: Plan):
        return (
            NeighborCandidate(neighbor.plan, neighbor.move, neighbor.move.inverse)
            for neighbor in generate_neighbors(scenario, current_plan, mode=mode)
            if neighbor.move.kind == "relocate"
        )

    return _generate


def compare_with_tabu(
    exact: ExactResult,
    scenario: Scenario,
    initial_plan: Plan,
    generate_neighbors: NeighborGenerator,
    **tabu_kwargs,
) -> OptimalityGap:
    """Exécuter ``tabu_search`` sur les mêmes données puis calculer l'écart à l'optimum."""
    result = tabu_search(scenario, initial_plan, generate_neighbors, **tabu_kwargs)
    return compute_optimality_gap(exact, result.cost, result.plan)
