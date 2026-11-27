"""MLPSurrogate — sklearn MLPRegressor as surrogate backend."""
from __future__ import annotations
import numpy as np
from symgene.surrogate.base import SurrogateBase


class MLPSurrogate(SurrogateBase):
    """Surrogate using sklearn MLPRegressor.

    Parameters
    ----------
    optimizer : Optimizer
    hidden_layer_sizes : tuple, default (100,)
    activation : str, default 'relu'
    max_iter : int, default 500
    n_samples : int, default 50
    maximize : bool, default False
    seed : int or None
    """

    def __init__(self, optimizer, hidden_layer_sizes=(100,), activation='relu',
                 max_iter=500, n_samples=50, maximize=False, seed=None):
        super().__init__(optimizer=optimizer, n_samples=n_samples,
                         maximize=maximize, seed=seed)
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.max_iter = max_iter
        self._model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPSurrogate":
        from sklearn.neural_network import MLPRegressor
        self._model = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=self.activation,
            max_iter=self.max_iter,
            random_state=self.seed,
        )
        self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Call fit() or optimize() first.")
        return self._model.predict(X)
