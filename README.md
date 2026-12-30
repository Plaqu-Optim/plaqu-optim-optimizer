# plaqu-optim-optimizer

Moteur Python indépendant de FastAPI et React. Structure initiale ; les algorithmes ne sont pas encore implémentés.

## Installation (PowerShell, Python 3.11+)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -c "from plaqu_optim import optimize; print('Import OK')"
```

## Modules

`models`, `stock`, `cost` (O1), `validator` (O2), `greedy` (O3), `neighborhood` (O4), `tabu` (O5), `simulation` (O6). `api.optimize(scenario, parameters)` réserve le point d'entrée et lève explicitement `NotImplementedError` tant que le moteur est absent.

Voir [l'architecture et la répartition](docs/architecture.md) et [les tests prévus](tests/README.md).

## O1 disponible

Modèle, préparation FEFO et coût : voir [O1](docs/O1.md). Lancer `python -m pytest` après installation des dépendances de développement.

## O5 : recherche tabou

Voir [l'interface O5](docs/O5.md). La recherche reçoit le plan initial d'O3 et les voisins faisables d'O4; l'intégration à `api.optimize` attend ces modules.
