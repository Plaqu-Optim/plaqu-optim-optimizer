"""Réservation locale FEFO (First Expired, First Out), sans mutation."""
from dataclasses import dataclass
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
    deficits = {}
    for demand in scenario.demands:
        remaining = demand.quantity
        candidates = sorted(
            (lot for lot in scenario.lots if lot.hospital_id == demand.hospital_id
             and lot.category == demand.category and lot.expires_on >= scenario.date),
            key=lambda lot: (lot.expires_on, lot.id),
        )
        for lot in candidates:
            used = min(remaining, surplus[lot.id])
            consumed[lot.id] += used
            surplus[lot.id] -= used
            remaining -= used
        deficits[demand.hospital_id, demand.category] = remaining
    return StockBalance(consumed, surplus, deficits)
