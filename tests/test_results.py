import numpy as np
import pytest
from symgene.primitive_set import PrimitiveSet
from symgene.population import Population
from symgene.evolver import SymGeneEvolver
from symgene.fitness import FitnessEvaluator
from symgene.metrics.regression import mse

try:
    import matplotlib
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

rng = np.random.default_rng(7)
X = rng.standard_normal((50, 2))
y = X[:, 0] ** 2 - X[:, 1]


def make_pset():
    pset = PrimitiveSet(n_inputs=2, feature_names=["x0", "x1"])
    pset.add_from_catalog(["add", "mul", "square", "sin"])
    pset.set_squash(lim=8)
    return pset


def make_result():
    pop = Population(name="pop1", pset=make_pset(), n_genes=2, pop_size=10,
                     fitness=FitnessEvaluator(metric=mse), combiner="ridge")
    evolver = SymGeneEvolver(populations=[pop], n_gen=2, seed=0, verbose=0)
    return evolver.fit(X, {"pop1": y})


@pytest.fixture(scope="module")
def mock_result():
    return make_result()


def test_get_solution_returns_individual_or_none(mock_result):
    sol = mock_result.get_solution("pop1", complexity_budget=1000)
    assert sol is None or hasattr(sol, "fitness")


def test_get_solution_respects_budget(mock_result):
    sol = mock_result.get_solution("pop1", complexity_budget=0)
    assert sol is None


def test_get_solution_missing_population(mock_result):
    sol = mock_result.get_solution("nonexistent", complexity_budget=1000)
    assert sol is None


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_plot_pareto_all_runs_without_error(mock_result):
    import matplotlib
    matplotlib.use("Agg")
    mock_result.plot_pareto_all(X, {"pop1": y})


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_plot_pareto_all_empty_result():
    from symgene.results import SymGeneResult
    empty = SymGeneResult({})
    empty.plot_pareto_all(X, {})
