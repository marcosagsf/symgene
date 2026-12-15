from __future__ import annotations
import os
import numpy as np

try:
    import dill as pickle
except ImportError:
    import pickle


class SymGeneResult(dict):
    """Dict-like container mapping population names to their results.

    Returned by :meth:`~symgene.SymGeneEvolver.fit`. Inherits ``dict``,
    so population results are accessed as ``result["population_name"]``.

    Examples
    --------
    >>> result["PPF"].best_fitness_   # doctest: +SKIP
    0.00123
    >>> result["PPF"].to_latex()      # doctest: +SKIP
    'x_{1}^{2} + \\\\sin{x_{2}}'
    >>> result.save("/tmp/my_result") # doctest: +SKIP
    """

    def save(self, path: str):
        """Serialize this result to ``path/result.sgr`` using dill.

        Parameters
        ----------
        path : str
            Directory path (created if it does not exist).
        """
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "result.sgr"), "wb") as f:
            pickle.dump(self, f)

    def plot_pareto_all(self, X: np.ndarray, y_dict: dict, figsize=None) -> None:
        """Plot Pareto front for all populations in a grid.

        Parameters
        ----------
        X : np.ndarray
        y_dict : dict mapping population name to target array
        figsize : tuple, optional
        """
        import matplotlib.pyplot as plt
        import matplotlib
        n = len(self)
        if n == 0:
            return
        fig, axes = plt.subplots(1, n, figsize=figsize or (5 * n, 4))
        if n == 1:
            axes = [axes]
        for ax, (name, pop_result) in zip(axes, self.items()):
            y = y_dict.get(name)
            if y is not None:
                pop_result.plot_pareto(X, y, ax=ax)
            ax.set_title(name)
        plt.tight_layout()
        if matplotlib.get_backend().lower() != 'agg':
            plt.show()

    def get_solution(self, population_name: str, complexity_budget: int):
        """Return best individual whose total node count <= complexity_budget.

        Parameters
        ----------
        population_name : str
        complexity_budget : int
            Maximum total nodes across all genes.

        Returns
        -------
        individual or None
        """
        pop_result = self.get(population_name)
        if pop_result is None:
            return None
        hof = list(pop_result._pop._hof)
        candidates = [
            ind for ind in hof
            if sum(len(g) for g in ind) <= complexity_budget
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda ind: ind.fitness.values[0])

    @classmethod
    def load(cls, path: str) -> "SymGeneResult":
        """Deserialize a result saved by :meth:`save`.

        Parameters
        ----------
        path : str
            Directory containing ``result.sgr``.

        Returns
        -------
        SymGeneResult
            Loaded result object.

        Warning
        -------
        This uses :mod:`pickle`/:mod:`dill` under the hood, which can execute
        arbitrary code while unpickling. **Only load ``.sgr`` files from a
        source you trust** — never load a file received from an untrusted or
        unauthenticated third party.
        """
        with open(os.path.join(path, "result.sgr"), "rb") as f:
            return pickle.load(f)
