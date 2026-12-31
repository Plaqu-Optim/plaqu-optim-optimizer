# plaqu-optim-optimizer

Moteur Python indépendant de FastAPI et React. O1, O2 et O3 sont disponibles. O5 contient la recherche tabou; son intégration attend O4.

## Installation (PowerShell, Python 3.11+)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -c "from plaqu_optim import optimize; print('Import OK')"
```

## Modules

`models`, `stock`, `cost` (O1), `validator` (O2), `greedy` (O3), `neighborhood` (O4), `tabu` (O5), `simulation` (O6). `api.optimize(scenario, parameters)` attend le raccordement O4 et B4.

Voir [l'architecture et la répartition](docs/architecture.md) et [les tests prévus](tests/README.md).

## Optimisation disponible

O1 fournit le modèle, la préparation FEFO et le coût ([documentation](docs/O1.md)). O2 valide les plans et O3 construit le plan glouton. O5 applique la recherche tabou sur un callback de voisins fourni par O4; voir [O5](docs/O5.md).

Lancer `python -m pytest` après installation des dépendances de développement.

## O5 : recherche tabou

Voir [l'interface O5](docs/O5.md). La recherche reçoit le plan initial d'O3 et les voisins faisables d'O4.

