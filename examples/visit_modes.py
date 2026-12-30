"""Cas O7 avec un arrêt utile entre les deux passages à B."""
from dataclasses import replace

from examples.reference import reference
from plaqu_optim.models import Demand, Distance, Hospital, Lot, Transfer, Visit


def with_intermediate_stop():
    scenario, plan = reference()
    scenario = replace(
        scenario,
        hospitals=(*scenario.hospitals, Hospital("D")),
        lots=(*scenario.lots, Lot("DZ", "D", "Z", 1, scenario.date)),
        demands=(*scenario.demands, Demand("C", "Z", 1)),
        distances=(*scenario.distances, Distance("B", "D", 2),
                   Distance("D", "C", 3), Distance("D", "B", 2)),
    )
    a, b, c = plan.visits
    d = Visit("vD", "D", pickups=("tZ",))
    c = replace(c, deliveries=("tY", "tZ"))
    combined = replace(
        plan, visits=(a, b, d, c),
        transfers=(*plan.transfers, Transfer("tZ", "DZ", "C", 1)),
    )
    separated = replace(combined, visits=(
        a, replace(b, pickups=()), d, replace(b, id="vB-2", deliveries=()), c,
    ))
    return scenario, combined, separated
