"""O5 : recherche tabou sur les voisins faisables fournis par O4."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import Callable, Hashable, Iterable, Literal

from .cost import evaluate_plan
from .greedy import greedy_plan
from .models import Plan, Scenario
from .neighborhood import generate_neighbors


@dataclass(frozen=True)
class NeighborCandidate:
    """Plan voisin faisable et identité du mouvement ainsi que de son inverse.

    O4 fournit une instance par voisin. L'identifiant inverse est mémorisé dans
    la liste tabou après le choix de ce voisin.
    """

    plan: Plan
    move_id: Hashable
    inverse_move_id: Hashable


@dataclass(frozen=True)
class TabuSearchResult:
    """Meilleur plan observé et mesures de recherche."""

    plan: Plan
    cost: float
    initial_cost: float
    iterations: int
    improvements: int
    runtime_ms: float
    stop_reason: str


NeighborGenerator = Callable[[Plan], Iterable[NeighborCandidate]]
PlanEvaluator = Callable[[Scenario, Plan], float]


_IMPROVEMENT_EPS = 1e-9


def _cost(scenario: Scenario, plan: Plan) -> float:
    return evaluate_plan(scenario, plan).total


def _validate_limit(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} doit être un entier strictement positif")


def tabu_search(
    scenario: Scenario,
    initial_plan: Plan,
    generate_neighbors: NeighborGenerator,
    *,
    max_iterations: int = 100,
    max_without_improvement: int = 20,
    tabu_tenure: int = 5,
    evaluator: PlanEvaluator | None = None,
) -> TabuSearchResult:
    """Améliorer le plan initial par recherche tabou.

    ``initial_plan`` est le résultat d'O3. O4 doit retourner uniquement des
    voisins faisables et associer à chaque voisin son mouvement inverse. Tous
    les voisins admissibles sont évalués; un voisin tabou peut être sélectionné
    seulement s'il bat strictement le meilleur coût global (aspiration).
    """
    _validate_limit(max_iterations, "max_iterations")
    _validate_limit(max_without_improvement, "max_without_improvement")
    _validate_limit(tabu_tenure, "tabu_tenure")
    if not isinstance(initial_plan, Plan):
        raise TypeError("initial_plan doit être un Plan produit par O3")

    score_plan = evaluator or _cost

    def score(plan: Plan) -> float:
        value = score_plan(scenario, plan)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError("L'évaluateur doit renvoyer un coût numérique fini")
        return float(value)

    started = perf_counter()
    current_plan = initial_plan
    initial_cost = score(current_plan)
    current_cost = initial_cost
    best_plan = current_plan
    best_cost = current_cost
    tabu_until: dict[Hashable, int] = {}
    iterations = 0
    improvements = 0
    iterations_without_improvement = 0
    stop_reason = "max_iterations"

    for iteration in range(1, max_iterations + 1):
        # Une durée T interdit le mouvement inverse pendant les T itérations
        # suivant son enregistrement.
        tabu_until = {move: expiry for move, expiry in tabu_until.items() if expiry >= iteration}
        admissible: list[tuple[float, NeighborCandidate]] = []
        for candidate in generate_neighbors(current_plan):
            if not isinstance(candidate, NeighborCandidate):
                raise TypeError("O4 doit produire des NeighborCandidate")
            candidate_cost = score(candidate.plan)
            is_tabu = tabu_until.get(candidate.move_id, 0) >= iteration
            aspiration = candidate_cost < best_cost - _IMPROVEMENT_EPS
            if not is_tabu or aspiration:
                admissible.append((candidate_cost, candidate))

        if not admissible:
            stop_reason = "no_admissible_neighbor"
            break

        next_cost, next_candidate = min(admissible, key=lambda item: item[0])
        current_plan = next_candidate.plan
        current_cost = next_cost
        iterations = iteration
        tabu_until[next_candidate.inverse_move_id] = iteration + tabu_tenure

        if current_cost < best_cost - _IMPROVEMENT_EPS:
            best_plan = current_plan
            best_cost = current_cost
            improvements += 1
            iterations_without_improvement = 0
        else:
            iterations_without_improvement += 1
            if iterations_without_improvement >= max_without_improvement:
                stop_reason = "max_without_improvement"
                break

    return TabuSearchResult(
        plan=best_plan,
        cost=best_cost,
        initial_cost=initial_cost,
        iterations=iterations,
        improvements=improvements,
        runtime_ms=(perf_counter() - started) * 1000,
        stop_reason=stop_reason,
    )


def o4_neighbor_generator(
    scenario: Scenario,
    *,
    mode: Literal["combined", "separated"] = "combined",
) -> NeighborGenerator:
    """Adapter le générateur O4 ``generate_neighbors`` à l'interface O5."""

    def _generate(current_plan: Plan) -> Iterable[NeighborCandidate]:
        return (
            NeighborCandidate(neighbor.plan, neighbor.move, neighbor.move.inverse)
            for neighbor in generate_neighbors(scenario, current_plan, mode=mode)
        )

    return _generate


def optimize_tabu(
    scenario: Scenario,
    *,
    initial_plan: Plan | None = None,
    mode: Literal["combined", "separated"] = "combined",
    max_iterations: int = 100,
    max_without_improvement: int = 20,
    tabu_tenure: int = 5,
    evaluator: PlanEvaluator | None = None,
) -> TabuSearchResult:
    """Chaîner O3 (glouton), O4 (voisins faisables) et O5 (recherche tabou)."""
    start_plan = greedy_plan(scenario).plan if initial_plan is None else initial_plan
    return tabu_search(
        scenario,
        start_plan,
        o4_neighbor_generator(scenario, mode=mode),
        max_iterations=max_iterations,
        max_without_improvement=max_without_improvement,
        tabu_tenure=tabu_tenure,
        evaluator=evaluator,
    )
