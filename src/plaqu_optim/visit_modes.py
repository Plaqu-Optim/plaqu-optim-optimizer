"""Règles O7 appliquées aux occurrences de visite du modèle O1."""
from dataclasses import dataclass
from enum import StrEnum

from .models import Plan, Scenario


class VisitMode(StrEnum):
    COMBINED = "combined"
    SEPARATED = "separated"


@dataclass(frozen=True)
class VisitLoad:
    visit_id: str
    arrival: int
    after_delivery: int
    departure: int


def check_visits(scenario: Scenario, plan: Plan, mode: VisitMode) -> tuple[VisitLoad, ...]:
    """Contrôler les opérations et la charge avant l'évaluation des stocks et trajets par O1."""
    mode = VisitMode(mode)
    origins = {lot.id: lot.hospital_id for lot in scenario.lots}
    transfers = {t.id: t for t in plan.transfers}
    pending = set(transfers)
    onboard = set()
    seen = set()
    load = 0
    trace = []
    previous = None

    for visit in plan.visits:
        site = visit.hospital_id
        if not visit.deliveries and not visit.pickups:
            raise ValueError(f"Visite sans opération : {visit.id}")
        if mode == VisitMode.COMBINED:
            if site in seen:
                raise ValueError(f"Visite répétée en mode combiné : {site}")
            seen.add(site)
        else:
            if visit.deliveries and visit.pickups:
                raise ValueError(f"Visite mixte en mode séparé : {visit.id}")
            if site == previous:
                raise ValueError(f"Trajet intermédiaire absent : {site}")
            operation = "delivery" if visit.deliveries else "pickup"
            if (site, operation) in seen:
                raise ValueError(f"Passage de même type répété : {site}")
            seen.add((site, operation))
        previous = site

        arrival = load
        for key in visit.deliveries:
            if key not in onboard:
                raise ValueError(f"Livraison sans collecte préalable : {key}")
            transfer = transfers[key]
            if transfer.destination_id != site:
                raise ValueError(f"Destination incorrecte : {key}")
            onboard.remove(key)
            load -= transfer.quantity

        after_delivery = load
        for key in visit.pickups:
            if key not in pending:
                raise ValueError(f"Collecte inconnue ou répétée : {key}")
            transfer = transfers[key]
            if origins.get(transfer.lot_id) != site:
                raise ValueError(f"Origine incorrecte : {key}")
            pending.remove(key)
            onboard.add(key)
            load += transfer.quantity
            if load > scenario.vehicle_capacity:
                raise ValueError(f"Capacité dépassée : {visit.id}")
        trace.append(VisitLoad(visit.id, arrival, after_delivery, load))

    if pending or onboard:
        raise ValueError("Transfert sans collecte ou sans livraison")
    return tuple(trace)
