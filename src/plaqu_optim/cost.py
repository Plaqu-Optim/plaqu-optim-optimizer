"""Évaluation d'un plan ; la validation de l'ordre et des charges relève de O2."""
from dataclasses import dataclass
from .compatibility import is_compatible
from .models import Plan, Scenario
from .stock import prepare_stock


@dataclass
class CostBreakdown:
    distance_km: float
    transport: float
    shortage: float
    expiration: float
    remaining_shortages: dict[tuple[str, str], int]
    expired_by_lot: dict[str, int]

    @property
    def total(self) -> float:
        return self.transport + self.shortage + self.expiration


def evaluate_plan(scenario: Scenario, plan: Plan) -> CostBreakdown:
    """Évaluer des transferts alloués ; O2 doit valider leur exécution physique.

    Les bornes d'allocation sont contrôlées pour éviter les pénalités négatives.
    Les opérations de visites, la capacité et l'ordre collecte/livraison ne sont
    pas validés ici. Un appel depuis une recherche doit d'abord passer par O2.
    """
    stock = prepare_stock(scenario)
    lots = {lot.id: lot for lot in scenario.lots}
    remaining = dict(stock.deficits)
    surplus = dict(stock.surplus_by_lot)
    for transfer in plan.transfers:
        if transfer.lot_id not in lots:
            raise ValueError("Lot inconnu")
        lot = lots[transfer.lot_id]
        if transfer.destination_id == lot.hospital_id:
            raise ValueError("Origine et destination identiques")
        target = transfer.target_category or lot.category
        if not is_compatible(lot.category, target):
            raise ValueError(f"Catégorie {lot.category} incompatible avec {target}")
        key = (transfer.destination_id, target)
        if key not in remaining or transfer.quantity > remaining[key]:
            raise ValueError("Destination/catégorie sans déficit suffisant")
        if transfer.quantity > surplus[lot.id]:
            raise ValueError("Surplus valide insuffisant")
        surplus[lot.id] -= transfer.quantity
        remaining[key] -= transfer.quantity
    if plan.transfers and not plan.visits:
        raise ValueError("Transferts sans tournée")
    hospitals = {h.id for h in scenario.hospitals}
    if any(v.hospital_id not in hospitals for v in plan.visits):
        raise ValueError("Visite d'un hôpital inconnu")
    distance = 0.0
    if plan.visits:
        route = [scenario.depot_id, *(v.hospital_id for v in plan.visits), scenario.depot_id]
        edges = {(edge.origin, edge.destination): edge.km for edge in scenario.distances}
        for origin, destination in zip(route, route[1:]):
            if (origin, destination) not in edges:
                raise ValueError(f"Trajet interdit ou distance manquante : {origin} -> {destination}")
            distance += edges[origin, destination]
    expired = {lot.id: surplus[lot.id] if lot.expires_on == scenario.date else 0 for lot in scenario.lots}
    return CostBreakdown(
        distance_km=distance,
        transport=distance * scenario.costs.per_km,
        shortage=sum(remaining.values()) * scenario.costs.per_shortage,
        expiration=sum(expired.values()) * scenario.costs.per_expired,
        remaining_shortages=remaining,
        expired_by_lot=expired,
    )
