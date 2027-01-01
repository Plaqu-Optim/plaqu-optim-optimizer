"""Exécution O6 : comparer les stratégies existantes sur les scénarios fixés du dépôt."""
from examples.reference import reference
from examples.small_exact import partial_capacity_three_hospitals, two_hospital_choice
from plaqu_optim.simulation import BenchmarkCase, compare_scenarios, format_comparison_table


def curated_cases() -> tuple[BenchmarkCase, ...]:
    """Scénarios fixes issus des exemples existants du dépôt (aucune donnée aléatoire)."""
    ref_scenario, ref_plan = reference()
    return (
        BenchmarkCase(
            name="reference_abc",
            scenario=ref_scenario,
            reference_plan=ref_plan,
            include_exact=True,
        ),
        BenchmarkCase(
            name="two_hospital_choice",
            scenario=two_hospital_choice(),
            include_exact=True,
        ),
        BenchmarkCase(
            name="partial_capacity_three_hospitals",
            scenario=partial_capacity_three_hospitals(),
            include_exact=True,
        ),
    )


def main() -> None:
    max_iterations = 100
    max_without_improvement = 20
    tabu_tenure = 5
    print(
        f"O6 — Comparaison reproductible "
        f"(max_iterations={max_iterations}, max_without_improvement={max_without_improvement}, "
        f"tabu_tenure={tabu_tenure}, mode='combined')"
    )
    comparisons = compare_scenarios(
        curated_cases(),
        max_iterations=max_iterations,
        max_without_improvement=max_without_improvement,
        tabu_tenure=tabu_tenure,
    )
    print(format_comparison_table(comparisons))


if __name__ == "__main__":
    main()
