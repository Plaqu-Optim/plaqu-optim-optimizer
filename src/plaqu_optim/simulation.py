"""O6 : simulation reproductible et comparaison de stratégies sur scénarios fixés.

Réutilise O1 (coût), O2 (validation), O3 (glouton), O5/O4 (recherche tabou) et,
en option sur les petites instances, O8 (énumération exacte). Ne génère aucune
donnée aléatoire et ne modifie jamais les scénarios d'entrée.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from .cost import evaluate_plan
from .exact import enumerate_exact_plans
from .greedy import greedy_plan
from .models import Plan, Scenario
from .tabu import optimize_tabu
from .tabu_modes import compare_tabu
from .validator import validate_plan
from .visit_modes import VisitMode, check_visits

StrategyName = Literal["no_sharing", "fixed_reference", "greedy", "tabu", "exact", "tabu_combined", "tabu_separated"]


@dataclass(frozen=True)
class BenchmarkCase:
    """Scénario nommé à évaluer dans une campagne de comparaison O6."""

    name: str
    scenario: Scenario
    reference_plan: Plan | None = None
    include_exact: bool = False
    max_transfers: int | None = None


@dataclass(frozen=True)
class StrategyResult:
    """Mesures validées d'une stratégie donnée sur un scénario."""

    scenario_name: str
    strategy: StrategyName
    feasible: bool
    total_cost: float
    transport_cost: float
    shortage_cost: float
    expiration_cost: float
    distance_km: float
    shortage_units: int
    expired_units: int
    visit_count: int
    gain_vs_baseline: float
    gain_percent: float | None
    plan: Plan
    iterations: int | None = None
    improvements: int | None = None
    stop_reason: str | None = None
    runtime_ms: float | None = None
    evaluated_plans: int | None = None
    feasible_plans: int | None = None


@dataclass(frozen=True)
class ScenarioComparison:
    """Résultats de toutes les stratégies comparées sur un même scénario."""

    scenario_name: str
    baseline_cost: float
    results: tuple[StrategyResult, ...]


def _validate_non_empty_name(name: str, label: str = "scenario_name") -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label} doit être une chaîne non vide")


def _validate_positive_int(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} doit être un entier strictement positif")


def _evaluate_strategy(
    scenario: Scenario,
    scenario_name: str,
    strategy: StrategyName,
    plan: Plan,
    baseline_cost: float,
    *,
    iterations: int | None = None,
    improvements: int | None = None,
    stop_reason: str | None = None,
    runtime_ms: float | None = None,
    evaluated_plans: int | None = None,
    feasible_plans: int | None = None,
) -> StrategyResult:
    """Valider un plan avec O2 avant de calculer son coût avec O1."""
    if strategy in ("tabu_combined", "tabu_separated"):
        check_visits(scenario, plan, VisitMode(strategy.removeprefix("tabu_")))
    else:
        validation = validate_plan(scenario, plan)
        if not validation.is_valid:
            details = "; ".join(f"{v.code}: {v.message}" for v in validation.violations)
            raise ValueError(f"Plan infaisable pour {scenario_name} / {strategy} ({details})")

    breakdown = evaluate_plan(scenario, plan)
    gain = baseline_cost - breakdown.total
    gain_percent = (gain / baseline_cost) * 100.0 if baseline_cost > 0 else None

    return StrategyResult(
        scenario_name=scenario_name,
        strategy=strategy,
        feasible=True,
        total_cost=breakdown.total,
        transport_cost=breakdown.transport,
        shortage_cost=breakdown.shortage,
        expiration_cost=breakdown.expiration,
        distance_km=breakdown.distance_km,
        shortage_units=sum(breakdown.remaining_shortages.values()),
        expired_units=sum(breakdown.expired_by_lot.values()),
        visit_count=len(plan.visits),
        gain_vs_baseline=gain,
        gain_percent=gain_percent,
        plan=plan,
        iterations=iterations,
        improvements=improvements,
        stop_reason=stop_reason,
        runtime_ms=runtime_ms,
        evaluated_plans=evaluated_plans,
        feasible_plans=feasible_plans,
    )


def compare_strategies(
    scenario: Scenario,
    *,
    scenario_name: str = "custom",
    reference_plan: Plan | None = None,
    max_iterations: int = 100,
    max_without_improvement: int = 20,
    tabu_tenure: int = 5,
    include_exact: bool = False,
    max_transfers: int | None = None,
    include_visit_modes: bool = False,
) -> ScenarioComparison:
    """Comparer ``no_sharing``, ``greedy`` (O3), ``tabu`` (O5/O4) et options sur un scénario.

    - ``include_visit_modes`` ajoute les deux recherches O7 à budget identique.
    - ``reference_plan`` (optionnel) est évalué sans présumer de son optimalité.
    - ``include_exact`` (optionnel, ``False`` par défaut) appelle O8 sur les petites instances.
    - Aucun ordre de coût n'est imposé : les valeurs retournées reflètent strictement O1.
    - Le scénario d'entrée n'est jamais modifié.
    """
    _validate_non_empty_name(scenario_name)
    _validate_positive_int(max_iterations, "max_iterations")
    _validate_positive_int(max_without_improvement, "max_without_improvement")
    _validate_positive_int(tabu_tenure, "tabu_tenure")
    if max_transfers is not None and (type(max_transfers) is not int or max_transfers < 0):
        raise ValueError("max_transfers doit être un entier positif ou nul")

    empty_plan = Plan()
    empty_validation = validate_plan(scenario, empty_plan)
    if not empty_validation.is_valid:
        details = "; ".join(f"{v.code}: {v.message}" for v in empty_validation.violations)
        raise ValueError(f"Le plan sans partage doit être faisable ({details})")
    baseline_cost = evaluate_plan(scenario, empty_plan).total

    results: list[StrategyResult] = [
        _evaluate_strategy(scenario, scenario_name, "no_sharing", empty_plan, baseline_cost)
    ]

    if reference_plan is not None:
        results.append(
            _evaluate_strategy(
                scenario, scenario_name, "fixed_reference", reference_plan, baseline_cost
            )
        )

    greedy_started = perf_counter()
    greedy = greedy_plan(scenario)
    greedy_ms = (perf_counter() - greedy_started) * 1000.0
    results.append(
        _evaluate_strategy(
            scenario,
            scenario_name,
            "greedy",
            greedy.plan,
            baseline_cost,
            runtime_ms=greedy_ms,
        )
    )

    tabu = optimize_tabu(
        scenario,
        initial_plan=greedy.plan,
        mode="combined",
        max_iterations=max_iterations,
        max_without_improvement=max_without_improvement,
        tabu_tenure=tabu_tenure,
    )
    results.append(
        _evaluate_strategy(
            scenario,
            scenario_name,
            "tabu",
            tabu.plan,
            baseline_cost,
            iterations=tabu.iterations,
            improvements=tabu.improvements,
            stop_reason=tabu.stop_reason,
            runtime_ms=tabu.runtime_ms,
        )
    )

    if include_visit_modes:
        modes = compare_tabu(
            scenario, max_iterations=max_iterations,
            max_without_improvement=max_without_improvement, tabu_tenure=tabu_tenure,
        )
        for strategy, run in (("tabu_combined", modes.combined), ("tabu_separated", modes.separated)):
            result = run.result
            results.append(_evaluate_strategy(
                scenario, scenario_name, strategy, result.plan, baseline_cost,
                iterations=result.iterations, improvements=result.improvements,
                stop_reason=result.stop_reason, runtime_ms=run.runtime_ms,
            ))

    if include_exact:
        exact_started = perf_counter()
        exact = enumerate_exact_plans(
            scenario, instance_name=scenario_name, max_transfers=max_transfers
        )
        exact_ms = (perf_counter() - exact_started) * 1000.0
        results.append(
            _evaluate_strategy(
                scenario,
                scenario_name,
                "exact",
                exact.best_plan,
                baseline_cost,
                runtime_ms=exact_ms,
                evaluated_plans=exact.evaluated_plans,
                feasible_plans=exact.feasible_plans,
            )
        )

    return ScenarioComparison(
        scenario_name=scenario_name,
        baseline_cost=baseline_cost,
        results=tuple(results),
    )


def compare_scenarios(
    cases: Sequence[BenchmarkCase],
    *,
    max_iterations: int = 100,
    max_without_improvement: int = 20,
    tabu_tenure: int = 5,
    include_visit_modes: bool = False,
) -> tuple[ScenarioComparison, ...]:
    """Exécuter la même comparaison de stratégies sur une liste de scénarios nommés."""
    if not cases:
        raise ValueError("Il faut fournir au moins un scénario à comparer")
    seen: set[str] = set()
    for case in cases:
        _validate_non_empty_name(case.name, "BenchmarkCase.name")
        if case.name in seen:
            raise ValueError(f"Nom de scénario dupliqué : {case.name}")
        seen.add(case.name)

    return tuple(
        compare_strategies(
            case.scenario,
            scenario_name=case.name,
            reference_plan=case.reference_plan,
            max_iterations=max_iterations,
            max_without_improvement=max_without_improvement,
            tabu_tenure=tabu_tenure,
            include_exact=case.include_exact,
            include_visit_modes=include_visit_modes,
            max_transfers=case.max_transfers,
        )
        for case in cases
    )


def format_comparison_table(comparisons: Sequence[ScenarioComparison]) -> str:
    """Produire un tableau texte lisible des résultats (sans inventer de valeurs)."""
    lines = [
        "| Scenario | Strategy | Feasible | Total | Transport | Shortage | Expiration | "
        "Distance (km) | Shortages | Expired | Visits | Gain | Gain (%) | Details |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | --- |",
    ]
    for comparison in comparisons:
        for row in comparison.results:
            gain_pct = f"{row.gain_percent:.1f}%" if row.gain_percent is not None else "n/a"
            details_parts: list[str] = []
            if row.iterations is not None:
                details_parts.append(
                    f"iter={row.iterations}, impr={row.improvements}, stop={row.stop_reason}"
                )
            if row.evaluated_plans is not None:
                details_parts.append(
                    f"evaluated={row.evaluated_plans}, feasible={row.feasible_plans}"
                )
            details = "; ".join(details_parts) if details_parts else "-"
            lines.append(
                f"| {row.scenario_name} | {row.strategy} | {row.feasible} | "
                f"{row.total_cost:g} | {row.transport_cost:g} | {row.shortage_cost:g} | "
                f"{row.expiration_cost:g} | {row.distance_km:g} | {row.shortage_units} | "
                f"{row.expired_units} | {row.visit_count} | {row.gain_vs_baseline:+g} | "
                f"{gain_pct} | {details} |"
            )
    return "\n".join(lines)
