from __future__ import annotations
import numpy as np
import deap.gp as gp
from typing import Any, Callable

from symgene.results import symbolic as _symbolic
from symgene.results import plotting as _plotting


class PopulationResult:
    """Results and analysis tools for one evolved population.

    Produced by :meth:`~symgene.SymGeneEvolver.fit`; accessed via
    ``result["population_name"]``.

    Attributes
    ----------
    history_ : list of dict
        Per-generation log entries with keys ``gen``, ``train_mse``,
        ``mean_train_mse``, ``std_train_mse``, ``n_genes``, and optionally
        ``val_r2``.
    """

    def __init__(self, population: Any, history: list[dict[str, Any]], evolver: Any) -> None:
        self._pop = population
        self._evolver = evolver
        self.history_ = history

    @property
    def best_individual_(self):
        """Best individual found across all generations (Hall of Fame rank-0)."""
        return self._pop.best

    @property
    def best_expression_(self) -> str:
        """String representation of the best individual's genes, joined by \" | \"."""
        ind = self.best_individual_
        if ind is None: return ""
        return " | ".join(str(gene) for gene in ind)

    @property
    def n_genes_(self) -> int:
        """Number of gene trees in the best individual."""
        ind = self.best_individual_
        return len(ind) if ind is not None else 0

    @property
    def coefficients_(self) -> np.ndarray | None:
        """Raw combiner coefficients for the best individual.

        These are the weights the combiner fits in *feature* space. For a
        linear/degree-1 combiner there is one per gene; when
        ``regression_degree > 1`` the vector lives in the expanded
        polynomial-feature space (so its length exceeds the gene count).
        For per-gene importances aligned with the genes, use
        :attr:`gene_weights_`.

        Returns ``None`` if no individual has been evaluated yet.
        """
        ind = self.best_individual_
        if ind is None or not hasattr(ind, '_combiner'): return None
        return ind._combiner.coef_

    @property
    def gene_weights_(self) -> np.ndarray | None:
        """Per-gene importance for the best individual (one value per gene).

        Absolute contribution of each gene to the combiner. Unlike
        :attr:`coefficients_`, this is always aligned with the genes, even
        when ``regression_degree > 1`` (polynomial terms are aggregated back
        onto their genes). Returns ``None`` if no individual has been
        evaluated yet.
        """
        ind = self.best_individual_
        if ind is None or not hasattr(ind, '_combiner'): return None
        return getattr(ind._combiner, 'gene_weights_', None)

    @property
    def best_fitness_(self) -> float:
        """Fitness score of the best individual (lower is better)."""
        ind = self.best_individual_
        return ind.fitness.values[0] if ind is not None else float('inf')

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._evolver._predict_individual(self.best_individual_, self._pop, X)

    def to_string(self) -> str:
        return self.best_expression_

    # ---- symbolic export (delegates to results.symbolic) ----

    def gene_sympy(self) -> list[Any]:
        """Per-gene SymPy expressions of the best individual.

        See :func:`symgene.results.symbolic.gene_sympy`.
        """
        return _symbolic.gene_sympy(self)

    def to_sympy(self) -> Any:
        """Fitted model as a single SymPy expression.

        See :func:`symgene.results.symbolic.to_sympy`.

        .. note::
           The output squash is a numerical guard applied during evaluation
           and is **not** part of the symbolic form, so the expression
           matches :meth:`predict` exactly only when squashing is disabled
           (or wherever gene outputs stay within the squash limit). Use
           :meth:`to_callable` for an exact numerical reproduction.
        """
        return _symbolic.to_sympy(self)

    def to_latex(self) -> str:
        """LaTeX string of the fitted model (see :meth:`to_sympy`)."""
        return _symbolic.to_latex(self)

    def to_callable(self) -> Callable[[np.ndarray], np.ndarray] | None:
        """Return a standalone Python callable wrapping the best individual.

        The returned function has the same behaviour as :meth:`predict` but
        does not hold a reference to the Population or Evolver — useful for
        exporting the model.

        Returns
        -------
        Callable[[np.ndarray], np.ndarray] or None
            Function ``f(X) -> y_pred``, or ``None`` if no individual exists.
        """
        ind = self.best_individual_
        pop = self._pop
        if ind is None: return None
        compiled = [gp.compile(gene, pop._deap_pset) for gene in ind]
        combiner = ind._combiner

        def fn(X: np.ndarray) -> np.ndarray:
            G = np.column_stack([[f(*row) for row in X] for f in compiled])
            return combiner.predict(G)
        return fn

    # ---- plotting (delegates to results.plotting) ----

    def plot_convergence(self, ax: Any = None) -> None:
        _plotting.plot_convergence(self, ax=ax)

    def plot_prediction(self, X: np.ndarray, y: np.ndarray, ax: Any = None) -> None:
        _plotting.plot_prediction(self, X, y, ax=ax)

    def plot_pareto(self, X: np.ndarray, y: np.ndarray, ax: Any = None) -> None:
        _plotting.plot_pareto(self, X, y, ax=ax)

    def plot_expression_tree(self, gene_idx: int = 0, ax: Any = None) -> None:
        _plotting.plot_expression_tree(self, gene_idx=gene_idx, ax=ax)

    def plot_gene_weights(self, ax: Any = None) -> None:
        _plotting.plot_gene_weights(self, ax=ax)

    def plot_feature_importances_(self, ax: Any = None) -> None:
        """Horizontal bar chart of feature importances."""
        _plotting.plot_feature_importances(self, ax=ax)

    def plot_evolution(self, figsize=None, title=None, log_scale=False, ax: Any = None) -> Any:
        """Plot fitness evolution curve over generations.

        Returns the matplotlib axes for external customization.
        """
        return _plotting.plot_evolution(self, figsize=figsize, title=title,
                                        log_scale=log_scale, ax=ax)

    # ---- importances & Pareto helpers ----

    @property
    def feature_importances_(self) -> np.ndarray | None:
        """Feature importances based on terminal node frequency in best individual.

        Counts how many times each input feature appears as a terminal node
        across all genes of the best individual, normalized to sum to 1.

        Returns
        -------
        np.ndarray of shape (n_features,) or None
            Normalized importances, or None if no individual exists.
        """
        ind = self.best_individual_
        if ind is None:
            return None
        feature_names = self._pop.pset.feature_names
        counts = np.zeros(len(feature_names))
        name_to_idx = {name: i for i, name in enumerate(feature_names)}
        total = 0
        for gene in ind:
            for node in gene:
                if isinstance(node, gp.Terminal):
                    val = getattr(node, "value", node.name)
                    if isinstance(val, str) and val in name_to_idx:
                        counts[name_to_idx[val]] += 1
                        total += 1
        if total == 0:
            return np.ones(len(feature_names)) / len(feature_names)
        return counts / total

    @property
    def pareto_front_(self) -> list:
        hof = list(self._pop._hof)
        if not hof: return []
        complexities = [sum(len(g) for g in ind) for ind in hof]
        errors = [ind.fitness.values[0] for ind in hof]
        front_idx = self._pareto_front_indices(complexities, errors)
        return [hof[i] for i in front_idx]

    def best_by_accuracy(self) -> Any:
        return self.best_individual_

    def best_by_simplicity(self, max_error: float = 0.1) -> Any:
        front = self.pareto_front_
        candidates = [ind for ind in front if ind.fitness.values[0] <= max_error]
        if not candidates: return front[-1] if front else self.best_individual_
        return min(candidates, key=lambda ind: sum(len(g) for g in ind))

    def best_by_pareto(self, weight: float = 0.5) -> Any:
        front = self.pareto_front_
        if not front: return self.best_individual_
        errors = np.array([ind.fitness.values[0] for ind in front])
        complexities = np.array([sum(len(g) for g in ind) for ind in front], float)
        e_norm = (errors - errors.min()) / (errors.max() - errors.min() + 1e-9)
        c_norm = (complexities - complexities.min()) / (complexities.max() - complexities.min() + 1e-9)
        scores = (1 - weight) * e_norm + weight * c_norm
        return front[int(np.argmin(scores))]

    @staticmethod
    def _pareto_front_indices(complexities, errors) -> list[int]:
        n = len(complexities)
        front = []
        for i in range(n):
            dominated = False
            for j in range(n):
                if i == j: continue
                if (complexities[j] <= complexities[i] and errors[j] <= errors[i] and
                        (complexities[j] < complexities[i] or errors[j] < errors[i])):
                    dominated = True; break
            if not dominated:
                front.append(i)
        return front
