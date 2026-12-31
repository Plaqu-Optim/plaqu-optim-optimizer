"""O7 : comparer les deux modes avec la même configuration O5."""
from dataclasses import dataclass
from time import perf_counter

from .comparison import ModeComparison, compare_modes
from .greedy_modes import search_mode
from .models import Scenario
from .tabu import TabuSearchResult, optimize_tabu
from .visit_modes import VisitMode


@dataclass(frozen=True)
class ModeRun:
    result: TabuSearchResult
    greedy_attempts: int
    runtime_ms: float


@dataclass(frozen=True)
class TabuComparison:
    combined: ModeRun
    separated: ModeRun
    report: ModeComparison


def compare_tabu(
    scenario: Scenario, *, max_iterations: int, max_without_improvement: int, tabu_tenure: int,
) -> TabuComparison:
    """Même plafond par phase, arrêt anticipé indépendant pour chaque mode."""
    def run(mode: VisitMode) -> ModeRun:
        started = perf_counter()
        # Le glouton O3 par défaut peut produire une visite mixte interdite en séparé.
        initial = search_mode(scenario, mode, budget=max_iterations)
        result = optimize_tabu(
            scenario, initial_plan=initial.plan, mode=mode.value,
            max_iterations=max_iterations, max_without_improvement=max_without_improvement,
            tabu_tenure=tabu_tenure,
        )
        return ModeRun(result, initial.attempts, (perf_counter() - started) * 1000)

    combined = run(VisitMode.COMBINED)
    separated = run(VisitMode.SEPARATED)
    report = compare_modes(scenario, combined.result.plan, separated.result.plan)
    return TabuComparison(combined, separated, report)
