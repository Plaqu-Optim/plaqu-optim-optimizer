"""Objets métier O1. Identifiants explicites et stables, quantités entières."""
from dataclasses import dataclass
from datetime import date
from math import isfinite


def quantity(value: int, name: str = "quantity") -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} doit être un entier positif ou nul")


def identifier(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Identifiant ou catégorie vide")


def weight(value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
        raise ValueError("Distance ou coût non fini ou négatif")


@dataclass(frozen=True)
class Hospital:
    id: str
    name: str = ""

    def __post_init__(self):
        identifier(self.id)


@dataclass(frozen=True)
class Lot:
    id: str
    hospital_id: str
    category: str
    quantity: int
    expires_on: date

    def __post_init__(self):
        for value in (self.id, self.hospital_id, self.category):
            identifier(value)
        quantity(self.quantity)
        if type(self.expires_on) is not date:
            raise ValueError("Date de péremption invalide")


@dataclass(frozen=True)
class Demand:
    hospital_id: str
    category: str
    quantity: int

    def __post_init__(self):
        identifier(self.hospital_id)
        identifier(self.category)
        quantity(self.quantity)


@dataclass(frozen=True)
class Distance:
    origin: str
    destination: str
    km: float

    def __post_init__(self):
        identifier(self.origin)
        identifier(self.destination)
        weight(self.km)


@dataclass(frozen=True)
class CostParameters:
    per_km: float = 1
    per_shortage: float = 10
    per_expired: float = 2

    def __post_init__(self):
        for value in (self.per_km, self.per_shortage, self.per_expired):
            weight(value)


@dataclass(frozen=True)
class Scenario:
    date: date
    hospitals: tuple[Hospital, ...]
    lots: tuple[Lot, ...]
    demands: tuple[Demand, ...]
    depot_id: str
    distances: tuple[Distance, ...]
    vehicle_capacity: int
    costs: CostParameters = CostParameters()

    def __post_init__(self):
        if type(self.date) is not date:
            raise ValueError("Date de scénario invalide")
        identifier(self.depot_id)
        quantity(self.vehicle_capacity, "vehicle_capacity")
        if self.vehicle_capacity == 0:
            raise ValueError("La capacité doit être strictement positive")
        hospitals = [h.id for h in self.hospitals]
        lots = [lot.id for lot in self.lots]
        if len(set(hospitals)) != len(hospitals) or len(set(lots)) != len(lots):
            raise ValueError("Identifiants dupliqués")
        if self.depot_id in hospitals:
            raise ValueError("Le dépôt doit être distinct des hôpitaux")
        if any(l.hospital_id not in hospitals for l in self.lots) or any(d.hospital_id not in hospitals for d in self.demands):
            raise ValueError("Hôpital inconnu")
        keys = [(d.hospital_id, d.category) for d in self.demands]
        if len(keys) != len(set(keys)):
            raise ValueError("Demande dupliquée par hôpital et catégorie")
        edges = [(d.origin, d.destination) for d in self.distances]
        if len(edges) != len(set(edges)):
            raise ValueError("Liaison dupliquée")
        nodes = set(hospitals) | {self.depot_id}
        if any(d.origin not in nodes or d.destination not in nodes for d in self.distances):
            raise ValueError("Liaison avec arrêt inconnu")


@dataclass(frozen=True)
class Transfer:
    id: str
    lot_id: str
    destination_id: str
    quantity: int
    target_category: str | None = None

    def __post_init__(self):
        for value in (self.id, self.lot_id, self.destination_id):
            identifier(value)
        if self.target_category is not None:
            identifier(self.target_category)
        quantity(self.quantity)
        if self.quantity == 0:
            raise ValueError("Un transfert doit être strictement positif")


@dataclass(frozen=True)
class Visit:
    id: str
    hospital_id: str
    deliveries: tuple[str, ...] = ()
    pickups: tuple[str, ...] = ()

    def __post_init__(self):
        identifier(self.id)
        identifier(self.hospital_id)


@dataclass(frozen=True)
class Plan:
    visits: tuple[Visit, ...] = ()
    transfers: tuple[Transfer, ...] = ()

    def __post_init__(self):
        for values in ([v.id for v in self.visits], [t.id for t in self.transfers]):
            if len(values) != len(set(values)):
                raise ValueError("Identifiants de visites ou transferts dupliqués")
