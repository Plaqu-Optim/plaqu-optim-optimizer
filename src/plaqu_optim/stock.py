"""Réservation locale FEFO (First Expired, First Out), sans mutation."""
from dataclasses import dataclass

from .compatibility import donor_versatility, is_compatible, recipient_flexibility
from .models import Scenario


@dataclass
class StockBalance:
    consumed_by_lot: dict[str, int]
    surplus_by_lot: dict[str, int]
    deficits: dict[tuple[str, str], int]


def prepare_stock(scenario: Scenario) -> StockBalance:
    consumed = {lot.id: 0 for lot in scenario.lots}
    # Les lots déjà périmés sont exclus, ceux expirant aujourd'hui restent utilisables.
    surplus = {lot.id: lot.quantity if lot.expires_on >= scenario.date else 0 for lot in scenario.lots}
    deficits: dict[tuple[str, str], int] = {}

    # Traiter d'abord les demandes les plus contraintes (ex. O- avant AB+).
    ordered_demands = sorted(
        scenario.demands,
        key=lambda demand: (recipient_flexibility(demand.category), demand.hospital_id, demand.category),
    )

    # Passe 1 : réserver les lots locaux de catégorie identique en FEFO.
    remaining_by_demand: dict[tuple[str, str], int] = {}
    for demand in ordered_demands:
        remaining = demand.quantity
        exact_candidates = sorted(
            (lot for lot in scenario.lots if lot.hospital_id == demand.hospital_id
             and lot.category == demand.category and lot.expires_on >= scenario.date),
            key=lambda lot: (lot.expires_on, lot.id),
        )
        for lot in exact_candidates:
            used = min(remaining, surplus[lot.id])
            consumed[lot.id] += used
            surplus[lot.id] -= used
            remaining -= used
        remaining_by_demand[demand.hospital_id, demand.category] = remaining

    # Passe 2 : compléter avec les lots locaux compatibles (du moins polyvalent au plus polyvalent, puis FEFO).
    for demand in ordered_demands:
        key = (demand.hospital_id, demand.category)
        remaining = remaining_by_demand[key]
        if remaining > 0:
            compat_candidates = sorted(
                (lot for lot in scenario.lots if lot.hospital_id == demand.hospital_id
                 and lot.category != demand.category
                 and is_compatible(lot.category, demand.category)
                 and lot.expires_on >= scenario.date),
                key=lambda lot: (donor_versatility(lot.category), lot.expires_on, lot.id),
            )
            for lot in compat_candidates:
                used = min(remaining, surplus[lot.id])
                consumed[lot.id] += used
                surplus[lot.id] -= used
                remaining -= used
        deficits[key] = remaining

    return StockBalance(consumed, surplus, deficits)
