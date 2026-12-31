import pytest

from examples.reference import reference
from plaqu_optim.sensitivity import sensitivity_analysis


def test_o9_cost_parameter_sensitivity_compares_greedy_and_tabu():
    scenario, _ = reference()
    original_costs = scenario.costs

    rows = sensitivity_analysis(scenario, "per_shortage", [10, 20], max_iterations=5)

    assert [(row.value, row.strategy) for row in rows] == [
        (10, "greedy"), (10, "tabu"), (20, "greedy"), (20, "tabu")
    ]
    assert all(row.feasible for row in rows)
    assert rows[0].total_cost == rows[1].total_cost
    assert rows[2].shortage_cost > rows[0].shortage_cost
    assert scenario.costs == original_costs


def test_o9_capacity_sensitivity_reports_partial_shortage():
    scenario, _ = reference()
    rows = sensitivity_analysis(scenario, "vehicle_capacity", [1, 4], max_iterations=5)

    assert rows[0].value == 1
    assert rows[0].shortage_units > 0
    assert rows[2].value == 4
    assert rows[2].feasible
    assert rows[3].value == 4
    assert rows[3].feasible
    assert all(row.feasible for row in rows)


@pytest.mark.parametrize("parameter,values", [("unknown", [1]), ("vehicle_capacity", [0]), ("per_km", [-1]), ("per_km", [])])
def test_o9_rejects_invalid_sensitivity_inputs(parameter, values):
    scenario, _ = reference()
    with pytest.raises(ValueError):
        sensitivity_analysis(scenario, parameter, values)  # type: ignore[arg-type]
