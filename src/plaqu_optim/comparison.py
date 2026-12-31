"""Comparer des plans O7 sans dépendance HTTP ni hypothèse d'optimalité."""
from collections import Counter
from dataclasses import dataclass

from .cost import CostBreakdown, evaluate_plan
from .models import Plan, Scenario
from .visit_modes import VisitMode, check_visits


@dataclass(frozen=True)
class ModeComparison:
    combined: CostBreakdown
    separated: CostBreakdown
    visit_delta: int
    missing_in_combined: dict[tuple[str, str], int]
    missing_in_separated: dict[tuple[str, str], int]

    @property
    def distance_delta(self) -> float:
        return self.separated.distance_km - self.combined.distance_km

    @property
    def shortage_delta(self) -> int:
        return (sum(self.separated.remaining_shortages.values())
                - sum(self.combined.remaining_shortages.values()))

    @property
    def cost_delta(self) -> float:
        return self.separated.total - self.combined.total


def _quantities(plan: Plan) -> Counter[tuple[str, str]]:
    # Les deux recherches peuvent attribuer des identifiants différents au même envoi.
    quantities = Counter()
    for transfer in plan.transfers:
        quantities[transfer.lot_id, transfer.destination_id] += transfer.quantity
    return quantities


def compare_modes(scenario: Scenario, combined: Plan, separated: Plan) -> ModeComparison:
    """Écarts = séparé moins combiné. Les envois manquants sont relatifs à l'autre plan."""
    check_visits(scenario, combined, VisitMode.COMBINED)
    check_visits(scenario, separated, VisitMode.SEPARATED)
    first, second = _quantities(combined), _quantities(separated)
    return ModeComparison(
        combined=evaluate_plan(scenario, combined),
        separated=evaluate_plan(scenario, separated),
        visit_delta=len(separated.visits) - len(combined.visits),
        missing_in_combined=dict(second - first),
        missing_in_separated=dict(first - second),
    )
