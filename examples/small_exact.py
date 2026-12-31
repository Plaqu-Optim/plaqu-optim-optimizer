"""Petites instances reproductibles pour la référence exacte O8."""
from datetime import date

from examples.reference import reference
from plaqu_optim.models import (
    CostParameters,
    Demand,
    Distance,
    Hospital,
    Lot,
    Scenario,
    Transfer,
)


def reference_abc_fixed() -> tuple[Scenario, tuple[Transfer, ...]]:
    """Scénario officiel A-B-C avec transferts fixés (4 X A->B, 3 Y B->C)."""
    scenario, plan = reference()
    return scenario, plan.transfers


def two_hospital_choice() -> Scenario:
    """2 hôpitaux (A -> B) permettant l'énumération complète des quantités 0..2."""
    day = date(2026, 12, 1)
    return Scenario(
        date=day,
        hospitals=(Hospital("A"), Hospital("B")),
        lots=(Lot("AX", "A", "X", 3, day),),
        demands=(Demand("B", "X", 2),),
        depot_id="O",
        distances=(
            Distance("O", "A", 4),
            Distance("A", "O", 4),
            Distance("O", "B", 4),
            Distance("B", "O", 4),
            Distance("A", "B", 2),
            Distance("B", "A", 2),
        ),
        vehicle_capacity=2,
        costs=CostParameters(per_km=1, per_shortage=10, per_expired=2),
    )


def partial_capacity_three_hospitals() -> Scenario:
    """3 hôpitaux avec capacité Q=2 : impose un arbitrage entre B (X) et C (Y)."""
    day = date(2026, 12, 1)
    return Scenario(
        date=day,
        hospitals=(Hospital("A"), Hospital("B"), Hospital("C")),
        lots=(
            Lot("AX", "A", "X", 2, day),
            Lot("AY", "A", "Y", 2, day),
        ),
        demands=(
            Demand("B", "X", 2),
            Demand("C", "Y", 2),
        ),
        depot_id="O",
        distances=(
            Distance("O", "A", 3),
            Distance("A", "O", 3),
            Distance("O", "B", 4),
            Distance("B", "O", 4),
            Distance("O", "C", 6),
            Distance("C", "O", 6),
            Distance("A", "B", 2),
            Distance("B", "A", 2),
            Distance("A", "C", 5),
            Distance("C", "A", 5),
            Distance("B", "C", 4),
            Distance("C", "B", 4),
        ),
        vehicle_capacity=2,
        costs=CostParameters(per_km=1, per_shortage=10, per_expired=2),
    )
