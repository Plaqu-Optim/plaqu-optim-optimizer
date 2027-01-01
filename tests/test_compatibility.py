from datetime import date

import pytest

from plaqu_optim.compatibility import BLOOD_GROUPS, is_compatible
from plaqu_optim.cost import evaluate_plan
from plaqu_optim.exact import enumerate_exact_plans
from plaqu_optim.greedy import greedy_plan
from plaqu_optim.models import (
    CostParameters,
    Demand,
    Distance,
    Hospital,
    Lot,
    Plan,
    Scenario,
    Transfer,
    Visit,
)
from plaqu_optim.stock import prepare_stock
from plaqu_optim.tabu import optimize_tabu
from plaqu_optim.validator import validate_plan

def test_platelet_model_requires_matching_abo_rh_group():
    assert len(BLOOD_GROUPS) == 8
    for recipient in BLOOD_GROUPS:
        for donor in BLOOD_GROUPS:
            assert is_compatible(donor, recipient) is (donor == recipient)


def test_synthetic_categories_require_exact_match():
    assert is_compatible("X", "X") is True
    assert is_compatible("Y", "Y") is True
    assert is_compatible("X", "Y") is False
    assert is_compatible("O-", "X") is False
    assert is_compatible("X", "AB+") is False


def test_local_stock_prefers_exact_match_and_protects_o_minus():
    day = date(2026, 12, 1)
    scenario = Scenario(
        date=day,
        hospitals=(Hospital("A"),),
        lots=(
            Lot("lot_Om", "A", "O-", 2, day),
            Lot("lot_ABp", "A", "AB+", 2, day),
        ),
        demands=(
            Demand("A", "O-", 2),
            Demand("A", "AB+", 2),
        ),
        depot_id="O",
        distances=(),
        vehicle_capacity=4,
    )
    balance = prepare_stock(scenario)
    assert balance.deficits == {("A", "O-"): 0, ("A", "AB+"): 0}
    assert balance.consumed_by_lot == {"lot_Om": 2, "lot_ABp": 2}


def test_local_stock_uses_compatible_donor_when_exact_stock_missing():
    day = date(2026, 12, 1)
    scenario = Scenario(
        date=day,
        hospitals=(Hospital("A"),),
        lots=(
            Lot("lot_Om", "A", "O-", 1, day),
            Lot("lot_Ap", "A", "A+", 2, day),
        ),
        demands=(Demand("A", "AB+", 2),),
        depot_id="O",
        distances=(),
        vehicle_capacity=4,
    )
    balance = prepare_stock(scenario)
    # A+ (moins polyvalent que O-) doit être consommé en priorité.
    assert balance.consumed_by_lot == {"lot_Ap": 2, "lot_Om": 0}
    assert balance.deficits == {("A", "AB+"): 0}


def _cross_group_scenario() -> Scenario:
    day = date(2026, 12, 1)
    return Scenario(
        date=day,
        hospitals=(Hospital("A"), Hospital("B")),
        lots=(Lot("lot_Om", "A", "O-", 2, day),),
        demands=(Demand("B", "O-", 2),),
        depot_id="O",
        distances=(
            Distance("O", "A", 4),
            Distance("A", "B", 2),
            Distance("B", "O", 4),
            Distance("O", "B", 4),
            Distance("B", "A", 2),
            Distance("A", "O", 4),
        ),
        vehicle_capacity=2,
        costs=CostParameters(per_km=1, per_shortage=10, per_expired=2),
    )


def test_validator_and_cost_accept_compatible_transfer_and_reject_incompatible():
    scenario = _cross_group_scenario()
    valid_plan = Plan(
        visits=(Visit("v1", "A", pickups=("t1",)), Visit("v2", "B", deliveries=("t1",))),
        transfers=(Transfer("t1", "lot_Om", "B", 2, target_category="O-"),),
    )
    assert validate_plan(scenario, valid_plan).is_valid
    breakdown = evaluate_plan(scenario, valid_plan)
    assert breakdown.distance_km == 10.0
    assert breakdown.shortage == 0.0
    assert breakdown.expiration == 0.0
    assert breakdown.total == 10.0

    # Un groupe différent ne peut pas couvrir une demande O-.
    reverse = Scenario(
        date=scenario.date,
        hospitals=scenario.hospitals,
        lots=(Lot("lot_ABp", "A", "AB+", 2, scenario.date),),
        demands=(Demand("B", "O-", 2),),
        depot_id="O",
        distances=scenario.distances,
        vehicle_capacity=2,
    )
    invalid_plan = Plan(
        visits=(Visit("v1", "A", pickups=("t1",)), Visit("v2", "B", deliveries=("t1",))),
        transfers=(Transfer("t1", "lot_ABp", "B", 2, target_category="O-"),),
    )
    result = validate_plan(reverse, invalid_plan)
    assert not result.is_valid
    assert result.violations[0].code == "INCOMPATIBLE_CATEGORY"


def test_greedy_tabu_and_exact_handle_cross_group_transfer():
    scenario = _cross_group_scenario()

    greedy = greedy_plan(scenario)
    assert greedy.validation.is_valid
    assert greedy.breakdown.total == 10.0
    assert greedy.plan.transfers[0].target_category == "O-"

    tabu = optimize_tabu(scenario, max_iterations=10, max_without_improvement=5, tabu_tenure=3)
    assert tabu.cost == 10.0
    assert validate_plan(scenario, tabu.plan).is_valid

    exact = enumerate_exact_plans(scenario, instance_name="cross_group")
    assert exact.optimal_cost == 10.0
    assert validate_plan(scenario, exact.best_plan).is_valid


def test_cost_rejects_incompatible_target_category():
    scenario = _cross_group_scenario()
    bad_plan = Plan(
        visits=(Visit("v1", "A", pickups=("t1",)), Visit("v2", "B", deliveries=("t1",))),
        transfers=(Transfer("t1", "lot_Om", "B", 1, target_category="O-"),),
    )
    with pytest.raises(ValueError):
        evaluate_plan(scenario, bad_plan)
