"""Tabular regression benchmarks for SymGene."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class TabularBenchmark:
    """Container for a tabular regression benchmark dataset."""
    X: np.ndarray
    y: np.ndarray
    name: str
    feature_names: list[str]

    @property
    def n_samples(self) -> int:
        return len(self.X)

    @property
    def n_features(self) -> int:
        return self.X.shape[1]


def list_tabular_benchmarks() -> list[str]:
    """Return names of available tabular benchmarks."""
    return [
        "concrete_strength",
        "auto_mpg",
        "energy_efficiency",
        "192_vinnie",
        "228_elusage",
        "503_wind",
    ]


def concrete_strength() -> TabularBenchmark:
    """Concrete compressive strength dataset (UCI).

    1030 samples, 8 features. Target: compressive strength (MPa).
    """
    from sklearn.datasets import fetch_openml
    data = fetch_openml(name="concrete_compressive_strength", version=1,
                        as_frame=True, parser="auto")
    df = data.frame.dropna()
    feature_cols = [c for c in df.columns if c != data.target]
    X = df[feature_cols].values.astype(float)
    y = df[data.target].values.astype(float)
    return TabularBenchmark(
        X=X, y=y,
        name="concrete_strength",
        feature_names=list(feature_cols),
    )


def auto_mpg() -> TabularBenchmark:
    """Auto MPG dataset (UCI).

    392 samples, 7 features. Target: fuel consumption (mpg).
    """
    from sklearn.datasets import fetch_openml
    data = fetch_openml(name="autoMpg", version=1, as_frame=True, parser="auto")
    df = data.frame.dropna()
    feature_cols = [c for c in df.columns if c != data.target]
    X = df[feature_cols].values.astype(float)
    y = df[data.target].values.astype(float)
    return TabularBenchmark(
        X=X, y=y,
        name="auto_mpg",
        feature_names=list(feature_cols),
    )


def energy_efficiency() -> TabularBenchmark:
    """Energy efficiency dataset (UCI).

    768 samples, 8 features. Target: heating load.
    """
    from sklearn.datasets import fetch_openml
    data = fetch_openml(name="energy_efficiency", version=2,
                        as_frame=True, parser="auto")
    df = data.frame.dropna()
    # Use heating load (Y1) as target
    feature_cols = [c for c in df.columns
                    if c not in ("Y1", "Y2", data.target)]
    if "Y1" in df.columns:
        y_col = "Y1"
    else:
        y_col = data.target
    X = df[feature_cols].values.astype(float)
    y = df[y_col].values.astype(float)
    return TabularBenchmark(
        X=X, y=y,
        name="energy_efficiency",
        feature_names=list(feature_cols),
    )


def load_pmlb(name: str) -> TabularBenchmark:
    """Load a Penn ML Benchmarks dataset by name.

    Requires pmlb: pip install pmlb

    Parameters
    ----------
    name : str
        Dataset name, e.g. '192_vinnie', '228_elusage', '503_wind'.

    Returns
    -------
    TabularBenchmark
    """
    try:
        from pmlb import fetch_data
    except ImportError:
        raise ImportError(
            "pmlb is required for load_pmlb(): pip install pmlb"
        )
    df = fetch_data(name, return_X_y=False)
    feature_cols = [c for c in df.columns if c != "target"]
    X = df[feature_cols].values.astype(float)
    y = df["target"].values.astype(float)
    return TabularBenchmark(
        X=X, y=y,
        name=name,
        feature_names=list(feature_cols),
    )
