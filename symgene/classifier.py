"""SymGeneClassifier — MGGP binary classifier (sklearn-compatible)."""
from __future__ import annotations
import numpy as np
from symgene.regressor import SymGeneRegressor


class SymGeneClassifier(SymGeneRegressor):
    """MGGP binary classifier.

    Evolves a MGGP regressor on the 0/1 labels (minimizing the regression
    metric inherited from ``SymGeneRegressor``) and applies a threshold to the
    continuous output to produce binary labels. Set ``use_sigmoid=True`` to map
    the raw output through a logistic function before thresholding, so that
    ``predict_proba`` returns values in ``[0, 1]``.

    Parameters
    ----------
    threshold : float, default 0.5
        Decision threshold applied to the (optionally sigmoid-transformed) MGGP
        output.
    use_sigmoid : bool, default False
        If True, applies a sigmoid to the raw output before thresholding so the
        score can be read as a probability. If False, the raw MGGP output is
        used directly and may fall outside ``[0, 1]``.
    **kwargs
        All SymGeneRegressor parameters (n_genes, pop_size, n_gen, etc.)

    Examples
    --------
    >>> from symgene import SymGeneClassifier
    >>> clf = SymGeneClassifier(n_gen=10, pop_size=20)
    >>> clf.fit(X_train, y_train)
    >>> clf.predict(X_test)
    array([0, 1, 1, ...])
    """

    def __init__(self, threshold: float = 0.5, use_sigmoid: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.threshold = threshold
        self.use_sigmoid = use_sigmoid

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary class predictions (0 or 1)."""
        raw = super().predict(X)
        if self.use_sigmoid:
            raw = 1.0 / (1.0 + np.exp(-raw))
        return (raw >= self.threshold).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return continuous MGGP output (interpreted as score/probability).

        If use_sigmoid=True, output is sigmoid-transformed to [0, 1].
        Otherwise returns raw MGGP output.
        """
        raw = super().predict(X)
        if self.use_sigmoid:
            return 1.0 / (1.0 + np.exp(-raw))
        return raw

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return accuracy score."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def get_params(self, deep: bool = True) -> dict:
        """Return estimator parameters including classifier-specific ones."""
        params = super().get_params(deep=deep)
        params["threshold"] = self.threshold
        params["use_sigmoid"] = self.use_sigmoid
        return params

    def set_params(self, **params):
        """Set estimator parameters including classifier-specific ones."""
        if "threshold" in params:
            self.threshold = params.pop("threshold")
        if "use_sigmoid" in params:
            self.use_sigmoid = params.pop("use_sigmoid")
        return super().set_params(**params)
