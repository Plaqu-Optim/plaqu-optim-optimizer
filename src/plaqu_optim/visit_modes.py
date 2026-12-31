"""Règles O7 appliquées aux occurrences de visite du modèle O1."""
from enum import StrEnum

from .models import Plan, Scenario
from .validator import VisitLoad, validate_plan


class VisitMode(StrEnum):
    COMBINED = "combined"
    SEPARATED = "separated"


def check_visits(scenario: Scenario, plan: Plan, mode: VisitMode) -> tuple[VisitLoad, ...]:
    """Appliquer les règles O7 puis déléguer la faisabilité et les charges à O2."""
    mode = VisitMode(mode)
    seen = set()
    previous = None
    for visit in plan.visits:
        site = visit.hospital_id
        if not visit.deliveries and not visit.pickups:
            raise ValueError(f"Visite sans opération : {visit.id}")
        if mode == VisitMode.SEPARATED:
            if visit.deliveries and visit.pickups:
                raise ValueError(f"Visite mixte en mode séparé : {visit.id}")
            if site == previous:
                raise ValueError(f"Trajet intermédiaire absent : {site}")
            operation = "delivery" if visit.deliveries else "pickup"
            if (site, operation) in seen:
                raise ValueError(f"Passage de même type répété : {site}")
            seen.add((site, operation))
        previous = site

    result = validate_plan(scenario, plan, allow_repeated_visits=mode == VisitMode.SEPARATED)
    if not result.is_valid:
        violation = result.violations[0]
        raise ValueError(f"{violation.code}: {violation.message}")
    return result.loads
