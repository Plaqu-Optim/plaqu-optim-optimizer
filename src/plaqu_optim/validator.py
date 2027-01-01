"""O2 : vérification physique des tournées et calcul des charges."""
from dataclasses import dataclass

from .compatibility import is_compatible
from .models import Plan, Scenario
from .stock import prepare_stock


@dataclass(frozen=True)
class VisitLoad:
    """Les trois états de la charge, en unités de plaquettes."""

    visit_id: str
    hospital_id: str
    arrival: int
    after_delivery: int
    departure: int


@dataclass(frozen=True)
class Violation:
    """Motif de refus exploitable par le moteur ou le backend."""

    code: str
    message: str
    visit_id: str | None = None
    transfer_id: str | None = None


@dataclass(frozen=True)
class ValidationResult:
    loads: tuple[VisitLoad, ...] = ()
    violations: tuple[Violation, ...] = ()

    @property
    def is_valid(self) -> bool:
        return not self.violations


def validate_plan(
    scenario: Scenario, plan: Plan, *, allow_repeated_visits: bool = False
) -> ValidationResult:
    """Vérifier un plan, sans modifier le scénario ni le plan.

    Le dépôt de départ et de retour est implicite. Par défaut, chaque hôpital
    est visité au plus une fois (mode de base). Le paramètre optionnel prépare
    O7 : les occurrences répétées sont alors identifiées par leur id distinct,
    mais les règles propres au mode séparé restent à implémenter dans O7.

    Les allocations sont vérifiées avec les stocks FEFO d'O1 avant la tournée.
    Chaque transfert doit être collecté une seule fois à l'origine de son lot,
    puis livré une seule fois à sa destination. À chaque visite, les livraisons
    ont toujours lieu avant les collectes. Une pénurie résiduelle est autorisée.

    Au premier refus, renvoyer son motif et les charges des visites entièrement
    validées jusque-là. Ne pas évaluer le coût si ``is_valid`` est faux.
    """
    loads: list[VisitLoad] = []

    def reject(code: str, message: str, *, visit_id: str | None = None,
               transfer_id: str | None = None) -> ValidationResult:
        return ValidationResult(tuple(loads), (Violation(code, message, visit_id, transfer_id),))

    hospitals = {hospital.id for hospital in scenario.hospitals}
    lots = {lot.id: lot for lot in scenario.lots}
    transfers = {transfer.id: transfer for transfer in plan.transfers}
    stock = prepare_stock(scenario)
    surplus = dict(stock.surplus_by_lot)
    deficits = dict(stock.deficits)

    # Vérifier les allocations cumulées, même si une opération est absente.
    for transfer in plan.transfers:
        tid = transfer.id
        lot = lots.get(transfer.lot_id)
        if lot is None:
            return reject("UNKNOWN_LOT", f"Lot inconnu : {transfer.lot_id}", transfer_id=tid)
        if transfer.destination_id not in hospitals:
            return reject("UNKNOWN_DESTINATION", f"Destination inconnue : {transfer.destination_id}", transfer_id=tid)
        if lot.hospital_id == transfer.destination_id:
            return reject("SAME_ORIGIN_DESTINATION", "Un transfert doit relier deux hôpitaux distincts", transfer_id=tid)
        if lot.expires_on < scenario.date:
            return reject("EXPIRED_LOT", f"Lot déjà périmé : {lot.id}", transfer_id=tid)
        if transfer.quantity > surplus[lot.id]:
            return reject("INSUFFICIENT_SURPLUS", f"Surplus valide insuffisant pour le lot {lot.id}", transfer_id=tid)
        target = transfer.target_category or lot.category
        if not is_compatible(lot.category, target):
            return reject("INCOMPATIBLE_CATEGORY", f"Catégorie {lot.category} incompatible avec {target} à {transfer.destination_id}", transfer_id=tid)
        key = (transfer.destination_id, target)
        if key not in deficits:
            return reject("INCOMPATIBLE_CATEGORY", f"Aucun besoin de catégorie {target} à {transfer.destination_id}", transfer_id=tid)
        if transfer.quantity > deficits[key]:
            return reject("EXCESS_DELIVERY", f"Déficit résiduel insuffisant à {transfer.destination_id} pour {target}", transfer_id=tid)
        surplus[lot.id] -= transfer.quantity
        deficits[key] -= transfer.quantity

    edges = {(edge.origin, edge.destination) for edge in scenario.distances}
    previous = scenario.depot_id
    visited: set[str] = set()
    picked: set[str] = set()
    delivered: set[str] = set()
    onboard: dict[str, int] = {}
    load = 0

    for visit in plan.visits:
        hid = visit.hospital_id
        vid = visit.id
        if hid not in hospitals:
            return reject("UNKNOWN_HOSPITAL", f"Hôpital inconnu : {hid}", visit_id=vid)
        if not allow_repeated_visits and hid in visited:
            return reject("REPEATED_VISIT", f"Hôpital déjà visité : {hid}", visit_id=vid)
        if (previous, hid) not in edges:
            return reject("FORBIDDEN_EDGE", f"Trajet interdit ou distance manquante : {previous} -> {hid}", visit_id=vid)
        visited.add(hid)
        arrival = load

        # Livrer avant de collecter, sans jamais retirer un transfert absent.
        for tid in visit.deliveries:
            transfer = transfers.get(tid)
            if transfer is None:
                return reject("UNKNOWN_TRANSFER", f"Transfert inconnu : {tid}", visit_id=vid, transfer_id=tid)
            if transfer.destination_id != hid:
                return reject("WRONG_DELIVERY_SITE", f"Livraison de {tid} au mauvais hôpital", visit_id=vid, transfer_id=tid)
            if tid in delivered:
                return reject("DUPLICATE_DELIVERY", f"Transfert déjà livré : {tid}", visit_id=vid, transfer_id=tid)
            if tid not in onboard:
                return reject("DELIVERY_BEFORE_PICKUP", f"Livraison avant collecte : {tid}", visit_id=vid, transfer_id=tid)
            load -= onboard.pop(tid)
            delivered.add(tid)
        after_delivery = load

        for tid in visit.pickups:
            transfer = transfers.get(tid)
            if transfer is None:
                return reject("UNKNOWN_TRANSFER", f"Transfert inconnu : {tid}", visit_id=vid, transfer_id=tid)
            if lots[transfer.lot_id].hospital_id != hid:
                return reject("WRONG_PICKUP_SITE", f"Collecte de {tid} à un hôpital différent de l'origine du lot", visit_id=vid, transfer_id=tid)
            if tid in picked:
                return reject("DUPLICATE_PICKUP", f"Transfert déjà collecté : {tid}", visit_id=vid, transfer_id=tid)
            new_load = load + transfer.quantity
            if new_load > scenario.vehicle_capacity:
                return reject("CAPACITY_EXCEEDED", f"Charge {new_load} supérieure à la capacité {scenario.vehicle_capacity}", visit_id=vid, transfer_id=tid)
            onboard[tid] = transfer.quantity
            picked.add(tid)
            load = new_load

        # Par construction, la charge ne peut ni devenir négative ni dépasser Q :
        # seules des quantités présentes sont retirées, et chaque ajout est borné.
        loads.append(VisitLoad(vid, hid, arrival, after_delivery, load))
        previous = hid

    if plan.visits and (previous, scenario.depot_id) not in edges:
        return reject("FORBIDDEN_EDGE", f"Retour au dépôt interdit : {previous} -> {scenario.depot_id}", visit_id=plan.visits[-1].id)
    if onboard or load != 0:
        return reject("NONEMPTY_RETURN", f"Retour au dépôt avec {load} unité(s) non livrée(s)", transfer_id=next(iter(onboard), None))
    for tid in transfers:
        if tid not in picked:
            return reject("MISSING_PICKUP", f"Transfert sans collecte : {tid}", transfer_id=tid)
        if tid not in delivered:
            return reject("MISSING_DELIVERY", f"Transfert sans livraison : {tid}", transfer_id=tid)

    return ValidationResult(tuple(loads))
