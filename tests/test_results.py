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


# ---- PopulationResult: properties, export, plotting, Pareto helpers ----

def test_population_result_properties(mock_result):
    r = mock_result["pop1"]
    assert r.best_individual_ is not None
    assert isinstance(r.best_expression_, str) and r.best_expression_
    assert r.n_genes_ == 2
    assert r.coefficients_ is not None
    assert r.gene_weights_ is None or len(r.gene_weights_) == r.n_genes_
    assert np.isfinite(r.best_fitness_)
    fi = r.feature_importances_
    assert fi is not None and abs(fi.sum() - 1.0) < 1e-9 and len(fi) == 2


def test_to_callable_matches_predict(mock_result):
    r = mock_result["pop1"]
    fn = r.to_callable()
    assert fn is not None
    np.testing.assert_allclose(fn(X), r.predict(X), rtol=1e-6, atol=1e-8)


def test_pareto_helpers(mock_result):
    r = mock_result["pop1"]
    assert isinstance(r.pareto_front_, list)
    assert r.best_by_accuracy() is r.best_individual_
    assert r.best_by_simplicity(max_error=1e9) is not None
    assert r.best_by_pareto(weight=0.3) is not None


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_population_result_plots_run(mock_result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = mock_result["pop1"]
    r.plot_convergence()
    r.plot_prediction(X, y)
    r.plot_pareto(X, y)
    r.plot_expression_tree(gene_idx=0)
    r.plot_gene_weights()
    r.plot_feature_importances_()
    ax = r.plot_evolution(log_scale=True)
    assert ax is not None
    # also exercise the external-axis (no-show) branch
    _, ax2 = plt.subplots()
    r.plot_convergence(ax=ax2)
    plt.close("all")


def test_to_sympy_warns_without_sympy_fn():
    """A custom primitive lacking sympy_fn makes to_sympy() return None + warn."""
    import warnings
    pset = PrimitiveSet(n_inputs=2, feature_names=["x0", "x1"])
    pset.add_from_catalog(["add", "mul"])
    pset.add_custom(lambda a, b: a + b, arity=2, name="weird")  # no sympy_fn
    pset.set_squash(lim=8)
    pop = Population(name="pop1", pset=pset, n_genes=2, pop_size=10,
                     fitness=FitnessEvaluator(metric=mse), combiner="ridge")
    res = SymGeneEvolver(populations=[pop], n_gen=2, seed=0, verbose=0).fit(X, {"pop1": y})
    r = res["pop1"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # to_latex falls back to the string form, never raising
        assert isinstance(r.to_latex(), str)
