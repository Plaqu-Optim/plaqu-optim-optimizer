# plaqu-optim-optimizer

Moteur Python indépendant de FastAPI et React. O1, O2, O3, O4 et O5 sont disponibles.

## Installation (PowerShell, Python 3.11+)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -c "from plaqu_optim import optimize; print('Import OK')"
```

## Modules

`models`, `stock`, `cost` (O1), `validator` (O2), `greedy` (O3), `neighborhood` (O4), `tabu` (O5), `simulation` (O6). `api.optimize(scenario, parameters)` attend le raccordement B4.

Voir [l'architecture et la répartition](docs/architecture.md) et [les tests prévus](tests/README.md).

## Optimisation disponible

O1 fournit le modèle, la préparation FEFO et le coût ([O1](docs/O1.md)). O2 valide les plans ([O2](docs/O2.md)), O3 construit le plan glouton initial, O4 génère les voisins faisables réversibles ([O4](docs/O4.md)) et O5 exécute la recherche tabou avec `optimize_tabu` ([O5](docs/O5.md)).

Lancer `python -m pytest` après installation des dépendances de développement.
