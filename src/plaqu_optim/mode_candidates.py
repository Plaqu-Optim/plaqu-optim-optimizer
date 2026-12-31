"""Candidats O7 pour de petits jeux de transferts fixés, indépendants de la recherche O5."""
from collections.abc import Iterator
from itertools import islice, permutations

from .cost import CostBreakdown, evaluate_plan
from .models import Plan, Scenario, Transfer, Visit
from .visit_modes import VisitMode, check_visits


def visit_blocks(scenario: Scenario, transfers: tuple[Transfer, ...], mode: VisitMode) -> tuple[Visit, ...]:
    """Créer les blocs déplaçables. L'identifiant d'un bloc reste stable lors d'un déplacement."""
    mode = VisitMode(mode)
    origins = {lot.id: lot.hospital_id for lot in scenario.lots}
    deliveries = {h.id: [] for h in scenario.hospitals}
    pickups = {h.id: [] for h in scenario.hospitals}
    for transfer in transfers:
        origin = origins.get(transfer.lot_id)
        if origin is None or transfer.destination_id not in deliveries:
            raise ValueError("Lot ou destination inconnu")
        pickups[origin].append(transfer.id)
        deliveries[transfer.destination_id].append(transfer.id)

    blocks = []
    for number, site in enumerate(deliveries, start=1):
        drop = tuple(deliveries[site])
        take = tuple(pickups[site])
        if mode == VisitMode.SEPARATED and drop and take:
            blocks.append(Visit(f"delivery-{number}", site, deliveries=drop))
            blocks.append(Visit(f"pickup-{number}", site, pickups=take))
        elif drop or take:
            blocks.append(Visit(f"visit-{number}", site, drop, take))
    return tuple(blocks)


def feasible_orders(
    scenario: Scenario, transfers: tuple[Transfer, ...], mode: VisitMode, *, budget: int,
) -> Iterator[tuple[Plan, CostBreakdown]]:
    """Examiner au plus budget ordres bruts, y compris les ordres refusés."""
    if type(budget) is not int or budget < 1:
        raise ValueError("Budget d'ordres invalide")
    blocks = visit_blocks(scenario, transfers, mode)
    for order in islice(permutations(blocks), budget):
        plan = Plan(order, transfers)
        try:
            check_visits(scenario, plan, mode)
            cost = evaluate_plan(scenario, plan)
        except ValueError:
            continue
        yield plan, cost
