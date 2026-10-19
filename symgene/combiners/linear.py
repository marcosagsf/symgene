import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from symgene.combiners.base import BaseCombiner, polynomial_feature_exprs

class LinearCombiner(BaseCombiner):
    """Ordinary least squares over gene outputs (no regularization).

    With ``degree > 1`` the gene-output matrix is expanded by
    ``PolynomialFeatures`` before the OLS fit, so cross-terms between genes
    are included — same featurization as ``RidgeCombiner`` but with a plain
    ``LinearRegression`` (no shrinkage).
    """

    def __init__(self, degree: int = 1):
        self.degree = degree
        self._poly: PolynomialFeatures | None = None
        self._model = LinearRegression()

    def _featurize(self, G: np.ndarray, fit: bool = False) -> np.ndarray:
        if self.degree > 1:
            if fit:
                self._poly = PolynomialFeatures(degree=self.degree, include_bias=False)
                return self._poly.fit_transform(G)
            return self._poly.transform(G)
        return G

    def fit(self, G: np.ndarray, y: np.ndarray) -> "LinearCombiner":
        features = self._featurize(G, fit=True)
        self._model.fit(features, y)
        self.coef_ = self._model.coef_.flatten()
        self.bias_ = float(self._model.intercept_)
        self._compute_gene_weights(G.shape[1])
        return self

    def predict(self, G: np.ndarray) -> np.ndarray:
        return self._model.predict(self._featurize(G))

    def _compute_gene_weights(self, n_genes: int):
        if self.degree > 1 and self._poly is not None:
            weights = np.zeros(n_genes)
            for gi in range(n_genes):
                mask = self._poly.powers_[:, gi] > 0
                weights[gi] = np.abs(self.coef_[mask]).sum()
            self.gene_weights_ = weights
        else:
            self.gene_weights_ = np.abs(self.coef_)

    def symbolic(self, gene_exprs: list):
        import sympy as sp
        if self.degree > 1 and self._poly is not None:
            feats = polynomial_feature_exprs(gene_exprs, self._poly)
        else:
            feats = gene_exprs
        model = sp.Float(self.bias_)
        for k, f in enumerate(feats):
            model += sp.Float(float(self.coef_[k])) * f
        return model
