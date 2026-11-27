"""Abstract base class for surrogate models."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Callable, Sequence
import numpy as np

from symgene.optimization.base import OptimResult


class SurrogateResult:
    """Result from surrogate-assisted optimization."""
    def __init__(self, x_best, f_best, f_true, optim_result, surrogate):
        self.x_best = x_best
        self.f_best = f_best
        self.f_true = f_true
        self.optim_result = optim_result
        self.surrogate = surrogate


class SurrogateBase(ABC):
    """Abstract interface for surrogate-assisted optimizers.

    Parameters
    ----------
    optimizer : Optimizer
        Metaheuristic optimizer to search the surrogate surface.
    n_samples : int
        Number of LHS samples for training. Default 50.
    maximize : bool
        If True, maximizes the objective. Default False.
    seed : int or None
        Random seed.
    """

    def __init__(self, optimizer, n_samples: int = 50,
                 maximize: bool = False, seed: int | None = None):
        self.optimizer = optimizer
        self.n_samples = n_samples
        self.maximize = maximize
        self.seed = seed

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "SurrogateBase":
        """Fit the surrogate on provided data."""
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using the fitted surrogate."""
        ...

    def optimize(self, fn: Callable[[np.ndarray], float],
                 bounds: Sequence[tuple[float, float]]) -> SurrogateResult:
        """Full pipeline: LHS sample -> fit -> PSO optimize -> evaluate true fn."""
        rng = np.random.default_rng(self.seed)
        lo = np.array([b[0] for b in bounds], dtype=float)
        hi = np.array([b[1] for b in bounds], dtype=float)
        X_train = self._lhs(rng, lo, hi, self.n_samples)
        sign = -1.0 if self.maximize else 1.0
        y_train = np.array([sign * fn(X_train[i]) for i in range(self.n_samples)])
        self.fit(X_train, y_train)

        def surrogate_fn(x: np.ndarray) -> float:
            return float(self.predict(x.reshape(1, -1))[0])

        optim_result = self.optimizer.optimize(surrogate_fn, bounds, seed=self.seed)
        f_true = sign * fn(optim_result.x_best)
        return SurrogateResult(
            x_best=optim_result.x_best,
            f_best=optim_result.f_best,
            f_true=float(f_true),
            optim_result=optim_result,
            surrogate=self,
        )

    @staticmethod
    def _lhs(rng, lo, hi, n):
        d = len(lo)
        result = np.empty((n, d))
        for j in range(d):
            perm = rng.permutation(n)
            result[:, j] = lo[j] + (perm + rng.uniform(0, 1, n)) / n * (hi[j] - lo[j])
        return result
