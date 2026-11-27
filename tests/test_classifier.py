"""Tests for SymGeneClassifier."""
import numpy as np
import pytest
from symgene.classifier import SymGeneClassifier
from symgene.primitive_set import PrimitiveSet


@pytest.fixture
def binary_data():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((60, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


def test_classifier_predict_binary(binary_data):
    X, y = binary_data
    clf = SymGeneClassifier(n_genes=2, pop_size=20, n_gen=5)
    clf.fit(X, y)
    preds = clf.predict(X)
    assert preds.dtype in (np.int32, np.int64, int) or np.issubdtype(preds.dtype, np.integer)
    assert set(np.unique(preds)).issubset({0, 1})


def test_classifier_predict_proba_shape(binary_data):
    X, y = binary_data
    clf = SymGeneClassifier(n_genes=2, pop_size=20, n_gen=5)
    clf.fit(X, y)
    proba = clf.predict_proba(X)
    assert proba.shape == (len(X),)


def test_classifier_score(binary_data):
    X, y = binary_data
    clf = SymGeneClassifier(n_genes=2, pop_size=20, n_gen=5)
    clf.fit(X, y)
    score = clf.score(X, y)
    assert 0.0 <= score <= 1.0


def test_classifier_sigmoid(binary_data):
    X, y = binary_data
    clf = SymGeneClassifier(n_genes=2, pop_size=20, n_gen=5, use_sigmoid=True)
    clf.fit(X, y)
    proba = clf.predict_proba(X)
    assert np.all(proba >= 0) and np.all(proba <= 1)


def test_classifier_get_params():
    clf = SymGeneClassifier(threshold=0.3, use_sigmoid=True, n_genes=4)
    params = clf.get_params()
    assert params["threshold"] == 0.3
    assert params["use_sigmoid"] is True
    assert params["n_genes"] == 4
