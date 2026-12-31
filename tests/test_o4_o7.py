"""Vérification croisée après intégration des branches O4 et O7."""
import pytest

from examples.visit_modes import with_intermediate_stop
from plaqu_optim import neighborhood
from plaqu_optim.cost import evaluate_plan
from plaqu_optim.greedy_modes import search_mode
from plaqu_optim.visit_modes import VisitMode, check_visits


@pytest.mark.skipif(not hasattr(neighborhood, "generate_neighbors"), reason="O4 non intégré")
@pytest.mark.parametrize("mode", list(VisitMode))
def test_greedy_neighbors_respect_visit_mode(mode):
    scenario, _, _ = with_intermediate_stop()
    start = search_mode(scenario, mode, budget=1000).plan
    neighbors = list(neighborhood.generate_neighbors(scenario, start, mode=mode))
    assert neighbors
    for neighbor in neighbors:
        loads = check_visits(scenario, neighbor.plan, mode)
        assert not loads or loads[-1].departure == 0
        assert evaluate_plan(scenario, neighbor.plan).total >= 0
        assert neighbor.move.inverse.inverse == neighbor.move
