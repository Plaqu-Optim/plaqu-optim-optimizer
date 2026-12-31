"""O9 : mesurer l'effet de variations de paramètres sur les plans calculés."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from .cost import evaluate_plan
from .greedy import greedy_plan
from .models import Scenario
from .tabu import optimize_tabu
from .validator import validate_plan

SensitivityParameter = Literal["per_km", "per_shortage", "per_expired", "vehicle_capacity"]


@dataclass(frozen=True)
class SensitivityResult:
    """Mesures d'une stratégie sur une valeur de paramètre donnée."""

    parameter: SensitivityParameter
    value: float | int
    strategy: Literal["greedy", "tabu"]
    total_cost: float
    transport_cost: float
    shortage_cost: float
    expiration_cost: float
    distance_km: float
    shortage_units: int
    expired_units: int
    visit_count: int
    feasible: bool
    tabu_iterations: int | None = None
    tabu_runtime_ms: float | None = None


def _scenario_with_value(
    scenario: Scenario, parameter: SensitivityParameter, value: float | int
) -> Scenario:
    if parameter == "vehicle_capacity":
        if type(value) is not int or value < 1:
            raise ValueError("vehicle_capacity doit être un entier strictement positif")
        return replace(scenario, vehicle_capacity=value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"{parameter} doit être un nombre positif ou nul")
    return replace(scenario, costs=replace(scenario.costs, **{parameter: value}))


def sensitivity_analysis(
    scenario: Scenario,
    parameter: SensitivityParameter,
    values: tuple[float | int, ...] | list[float | int],
    *,
    max_iterations: int = 100,
    max_without_improvement: int = 20,
    tabu_tenure: int = 5,
) -> tuple[SensitivityResult, ...]:
    """Comparer O3 et O5 en faisant varier un seul coût ou la capacité.

    Le scénario source reste inchangé. Chaque valeur est évaluée sur une copie
    du scénario, et les résultats gardent l'ordre des valeurs fournies.
    """
    if parameter not in ("per_km", "per_shortage", "per_expired", "vehicle_capacity"):
        raise ValueError(f"Paramètre de sensibilité non pris en charge : {parameter}")
    if not values:
        raise ValueError("Il faut fournir au moins une valeur à tester")

    results: list[SensitivityResult] = []
    for value in values:
        varied = _scenario_with_value(scenario, parameter, value)
        greedy = greedy_plan(varied)
        tabu = optimize_tabu(
            varied,
            initial_plan=greedy.plan,
            max_iterations=max_iterations,
            max_without_improvement=max_without_improvement,
            tabu_tenure=tabu_tenure,
        )
        for strategy, plan, iterations, runtime in (
            ("greedy", greedy.plan, None, None),
            ("tabu", tabu.plan, tabu.iterations, tabu.runtime_ms),
        ):
            breakdown = evaluate_plan(varied, plan)
            results.append(SensitivityResult(
                parameter=parameter,
                value=value,
                strategy=strategy,
                total_cost=breakdown.total,
                transport_cost=breakdown.transport,
                shortage_cost=breakdown.shortage,
                expiration_cost=breakdown.expiration,
                distance_km=breakdown.distance_km,
                shortage_units=sum(breakdown.remaining_shortages.values()),
                expired_units=sum(breakdown.expired_by_lot.values()),
                visit_count=len(plan.visits),
                feasible=validate_plan(varied, plan).is_valid,
                tabu_iterations=iterations,
                tabu_runtime_ms=runtime,
            ))
    return tuple(results)
