"""Règle de compatibilité simplifiée pour le simulateur universitaire de plaquettes.

Le modèle demande un groupe identique entre le lot donneur et le besoin receveur.
Il ne représente pas un protocole clinique de transfusion.
"""
from __future__ import annotations

BLOOD_GROUPS: tuple[str, ...] = ("O-", "O+", "A-", "A+", "B-", "B+", "AB-", "AB+")
COMPATIBLE_RECIPIENTS: dict[str, tuple[str, ...]] = {group: (group,) for group in BLOOD_GROUPS}
COMPATIBLE_DONORS: dict[str, tuple[str, ...]] = {group: (group,) for group in BLOOD_GROUPS}


def is_compatible(donor_category: str, recipient_category: str) -> bool:
    """Un lot couvre uniquement une demande de groupe identique dans ce modèle."""
    return donor_category == recipient_category


def donor_versatility(category: str) -> int:
    """Nombre de groupes receveurs servis par un lot."""
    return 1


def recipient_flexibility(category: str) -> int:
    """Nombre de groupes donneurs compatibles avec une demande."""
    return 1
