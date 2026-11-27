"""KerasSurrogate — any Keras model as surrogate backend."""
from __future__ import annotations
import numpy as np
from symgene.surrogate.base import SurrogateBase


class KerasSurrogate(SurrogateBase):
    """Surrogate wrapping a compiled Keras model.

    Requires tensorflow (pip install tensorflow).

    Parameters
    ----------
    model : keras.Model
        Compiled Keras model.
    optimizer : Optimizer
    n_samples : int, default 50
    maximize : bool, default False
    seed : int or None
    """

    def __init__(self, model, optimizer, n_samples=50, maximize=False, seed=None):
        super().__init__(optimizer=optimizer, n_samples=n_samples,
                         maximize=maximize, seed=seed)
        self.model = model

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KerasSurrogate":
        try:
            import tensorflow  # noqa: F401
        except ImportError:
            raise ImportError("tensorflow is required: pip install tensorflow")
        self.model.fit(X, y, epochs=50, verbose=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        try:
            import tensorflow  # noqa: F401
        except ImportError:
            raise ImportError("tensorflow is required: pip install tensorflow")
        return self.model.predict(X, verbose=0).ravel()
