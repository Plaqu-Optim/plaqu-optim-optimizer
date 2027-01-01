"""Comparaison O7 par insertions O3 avant intégration de la recherche tabou."""
from collections.abc import Iterator
from dataclasses import dataclass

from .cost import CostBreakdown, evaluate_plan
from .greedy import Candidate, Plan as Draft, candidates_from_scenario, insertions, to_official_plan
from .models import Plan, Scenario
from .visit_modes import VisitMode, check_visits


@dataclass(frozen=True)
class SearchResult:
    plan: Plan
    cost: CostBreakdown
    attempts: int


def _extensions(current: Draft, candidates: tuple[Candidate, ...]) -> Iterator[Draft]:
    for candidate in candidates:
        yield from insertions(current, candidate)


def _pairs(candidates: tuple[Candidate, ...]) -> Iterator[Draft]:
    # Une liaison de retour peut manquer pour un transfert isolé.
    # Partir de chaque premier envoi et essayer d'enchaîner un autre envoi.
    if len(candidates) < 2:
        return
    for first in _extensions(Draft(), candidates):
        start = first.transfers[0]
        for second in candidates:
            if (second.lot_id, second.destination, second.category) == (start.lot_id, start.destination, start.category):
                continue
            yield from insertions(first, second)


def search_mode(scenario: Scenario, mode: VisitMode, *, budget: int) -> SearchResult:
    """Même plafond de tentatives par mode, y compris les insertions refusées."""
    mode = VisitMode(mode)
    if type(budget) is not int or budget <= 0:
        raise ValueError("Budget invalide")
    candidates = tuple(sorted(candidates_from_scenario(scenario), key=lambda c: (
        c.expires_on, c.lot_id, c.destination, c.category,
    )))
    current = Draft()
    best = SearchResult(Plan(), evaluate_plan(scenario, Plan()), 0)
    attempts = 0
    pairs = False
    while attempts < budget:
        trials = _pairs(candidates) if pairs else _extensions(current, candidates)
        winner = None
        for trial in trials:
            attempts += 1
            plan = to_official_plan(trial)
            try:
                check_visits(scenario, plan, mode)
            except ValueError:
                pass
            else:
                cost = evaluate_plan(scenario, plan)
                if cost.total < best.cost.total - 1e-9:
                    best = SearchResult(plan, cost, attempts)
                    winner = trial
                    if pairs:
                        # Première amorce améliorante, puis retour aux insertions simples.
                        break
            if attempts == budget:
                break
        if winner is not None:
            current = winner
            pairs = False
        elif not current.transfers and not pairs:
            pairs = True
        else:
            break
    return SearchResult(best.plan, best.cost, attempts)
