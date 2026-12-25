"""Scénario métier de référence, indépendant du futur schéma HTTP B2."""
from datetime import date, timedelta
from plaqu_optim.models import Demand, Distance, Hospital, Lot, Plan, Scenario, Transfer, Visit


def reference():
    day = date(2026, 12, 1)
    scenario = Scenario(
        date=day, hospitals=tuple(Hospital(h) for h in ("A", "B", "C")),
        lots=(Lot("AX", "A", "X", 5, day), Lot("BY", "B", "Y", 3, day + timedelta(days=1))),
        demands=(Demand("B", "X", 4), Demand("C", "Y", 3)), depot_id="O",
        distances=(Distance("O", "A", 8), Distance("A", "B", 3), Distance("B", "C", 4), Distance("C", "O", 5)),
        vehicle_capacity=4,
    )
    plan = Plan(
        visits=(Visit("vA", "A", pickups=("tX",)), Visit("vB", "B", deliveries=("tX",), pickups=("tY",)), Visit("vC", "C", deliveries=("tY",))),
        transfers=(Transfer("tX", "AX", "B", 4), Transfer("tY", "BY", "C", 3)),
    )
    return scenario, plan
