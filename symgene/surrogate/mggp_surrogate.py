"""
Surrogate-assisted optimization using MGGP as the surrogate model.

Workflow:
  1. Sample the objective function at training points
  2. Fit a SymGeneRegressor surrogate on those samples
  3. Use an Optimizer to minimize/maximize on the surrogate
  4. Return the best point found, plus the surrogate model
"""
from __future__ import annotations
import numpy as np

from symgene.regressor import SymGeneRegressor
from symgene.surrogate.base import SurrogateBase, SurrogateResult  # noqa: F401 (re-exported for backward compat)


class SymGeneSurrogate(SurrogateBase):
    """MGGP surrogate-assisted optimizer.

    Parameters
    ----------
    regressor : SymGeneRegressor
        MGGP model used as surrogate. Caller configures it fully.
    optimizer : Optimizer
        Metaheuristic optimizer (e.g. PSOOptimizer) used to search the surrogate.
    n_samples : int
        Number of random Latin-hypercube samples used to train the surrogate.
    maximize : bool
        If True, maximizes the objective (internally negates for optimizer).
    seed : int | None
        Random seed for sampling.
    """

    def __init__(
        self,
        regressor: SymGeneRegressor,
        optimizer,
        n_samples: int = 50,
        maximize: bool = False,
        seed: int | None = None,
    ):
        super().__init__(optimizer=optimizer, n_samples=n_samples,
                         maximize=maximize, seed=seed)
        self.regressor = regressor
        self.surrogate_: SymGeneRegressor | None = None
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SymGeneSurrogate":
        """Fit the surrogate on provided (X, y) data."""
        self.X_train_ = X
        self.y_train_ = y
        self.surrogate_ = self.regressor
        self.surrogate_.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using the fitted surrogate."""
        if self.surrogate_ is None:
            raise RuntimeError("Call fit() or optimize() first.")
        return self.surrogate_.predict(X)
