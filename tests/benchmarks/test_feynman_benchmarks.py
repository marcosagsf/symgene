"""Tests for Feynman SR benchmarks."""
import numpy as np
import pytest
from symgene.benchmarks.feynman import load_feynman, list_feynman, FeynmanBenchmark


def test_list_feynman_has_entries():
    entries = list_feynman()
    assert len(entries) >= 20
    for e in entries:
        assert "name" in e and "formula" in e


def test_load_feynman_gaussian():
    ds = load_feynman("I.6.20", n_samples=200)
    assert isinstance(ds, FeynmanBenchmark)
    assert ds.X.shape == (200, 1)
    assert ds.y.shape == (200,)
    assert np.all(np.isfinite(ds.y))


def test_load_feynman_unknown_raises():
    with pytest.raises(ValueError, match="Unknown Feynman"):
        load_feynman("UNKNOWN.0.0")


@pytest.mark.parametrize("name", ["I.6.20", "I.12.1", "II.2.42", "I.14.4"])
def test_load_feynman_various(name):
    ds = load_feynman(name, n_samples=100)
    assert ds.n_samples > 0
    assert np.all(np.isfinite(ds.y))
