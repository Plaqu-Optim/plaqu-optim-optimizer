"""Cas O7 avec un arrêt utile entre les deux passages à B."""
from dataclasses import replace

from examples.reference import reference
from plaqu_optim.comparison import compare_modes
from plaqu_optim.mode_candidates import feasible_orders
from plaqu_optim.models import Demand, Distance, Hospital, Lot, Transfer, Visit
from plaqu_optim.visit_modes import VisitMode


def with_intermediate_stop():
    scenario, plan = reference()
    scenario = replace(
        scenario,
        hospitals=(*scenario.hospitals, Hospital("D")),
        lots=(*scenario.lots, Lot("DX", "D", "X", 1, scenario.date)),
        demands=(*scenario.demands, Demand("C", "X", 1)),
        distances=(*scenario.distances, Distance("B", "D", 2),
                   Distance("D", "C", 3), Distance("D", "B", 2)),
    )
    a, b, c = plan.visits
    d = Visit("vD", "D", pickups=("tDX",))
    c = replace(c, deliveries=("tY", "tDX"))
    combined = replace(
        plan, visits=(a, b, d, c),
        transfers=(*plan.transfers, Transfer("tDX", "DX", "C", 1)),
    )
    separated = replace(combined, visits=(
        a, replace(b, pickups=()), d, replace(b, id="vB-2", deliveries=()), c,
    ))
    return scenario, combined, separated


def main():
    scenario, reference_plan, _ = with_intermediate_stop()
    budget = 120
    plans = {}
    print(f"Transferts fixés · au plus {budget} ordres par mode")
    for mode in VisitMode:
        candidates = feasible_orders(scenario, reference_plan.transfers, mode, budget=budget)
        best = min(candidates, key=lambda pair: pair[1].total, default=None)
        if best is None:
            print(f"{mode} : aucun plan trouvé dans le budget")
            return
        plan, cost = best
        plans[mode] = plan
        route = [scenario.depot_id, *(v.hospital_id for v in plan.visits), scenario.depot_id]
        print(f"{mode} : {' -> '.join(route)} | {cost.distance_km:g} km | {cost.total:g} pts")
    report = compare_modes(scenario, plans[VisitMode.COMBINED], plans[VisitMode.SEPARATED])
    print(f"Séparé moins combiné : visites {report.visit_delta:+d}, "
          f"distance {report.distance_delta:+g} km, déficit {report.shortage_delta:+d}, "
          f"coût {report.cost_delta:+g} pts")


if __name__ == "__main__":
    main()
