"""Tests for tabular benchmarks."""
import numpy as np
import pytest
from symgene.benchmarks.tabular import (
    TabularBenchmark, list_tabular_benchmarks, energy_efficiency
)


def test_list_tabular_benchmarks():
    names = list_tabular_benchmarks()
    assert isinstance(names, list)
    assert len(names) >= 3
    assert "concrete_strength" in names


def test_energy_efficiency_shape():
    try:
        ds = energy_efficiency()
    except Exception:
        pytest.skip("energy_efficiency requires network access or sklearn openml")
    assert isinstance(ds, TabularBenchmark)
    assert ds.X.shape[1] == ds.n_features
    assert len(ds.y) == ds.n_samples
    assert not np.any(np.isnan(ds.X))
    assert not np.any(np.isnan(ds.y))


def test_load_pmlb_import_error():
    """load_pmlb raises ImportError when pmlb not installed."""
    import sys
    pmlb_available = "pmlb" in sys.modules
    if pmlb_available:
        pytest.skip("pmlb is installed; can't test ImportError")
    from symgene.benchmarks.tabular import load_pmlb
    with pytest.raises(ImportError, match="pip install pmlb"):
        load_pmlb("192_vinnie")
