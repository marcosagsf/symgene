"""Feynman Symbolic Regression Benchmarks (Udrescu & Tegmark, 2020)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class FeynmanBenchmark:
    """A benchmark from the Feynman Lectures on Physics."""
    X: np.ndarray
    y: np.ndarray
    name: str
    formula: str
    feature_names: list[str]
    n_samples: int = 500


# Each entry: (name, formula_str, feature_names, bounds_list, fn)
_FEYNMAN_REGISTRY: list[dict] = [
    {
        "name": "I.6.20",
        "formula": "exp(-theta^2/2)/sqrt(2*pi)",
        "feature_names": ["theta"],
        "bounds": [(-3.0, 3.0)],
        "fn": lambda X: np.exp(-X[:, 0]**2 / 2) / np.sqrt(2 * np.pi),
    },
    {
        "name": "I.9.18",
        "formula": "F/(m*(1/sqrt(1-v^2/c^2)-1))",
        "feature_names": ["x1", "x2", "x3", "m", "q1", "q2", "eps", "t"],
        "bounds": [(1.0, 5.0)] * 8,
        "fn": lambda X: (X[:, 0] - X[:, 1]) / ((X[:, 2] - X[:, 3])**2 + (X[:, 4] - X[:, 5])**2 + (X[:, 6] - X[:, 7])**2),
    },
    {
        "name": "I.12.1",
        "formula": "F1+F2",
        "feature_names": ["F1", "F2"],
        "bounds": [(1.0, 5.0), (1.0, 5.0)],
        "fn": lambda X: X[:, 0] + X[:, 1],
    },
    {
        "name": "I.12.2",
        "formula": "q1*q2/(4*pi*eps*r^2)",
        "feature_names": ["q1", "q2", "eps", "r"],
        "bounds": [(1.0, 5.0)] * 4,
        "fn": lambda X: X[:, 0] * X[:, 1] / (4 * np.pi * X[:, 2] * X[:, 3]**2),
    },
    {
        "name": "I.15.1",
        "formula": "x1-u*t/sqrt(1-u^2/c^2)",
        "feature_names": ["x", "u", "c", "t"],
        "bounds": [(1.0, 5.0)] * 4,
        "fn": lambda X: (X[:, 0] - X[:, 1] * X[:, 3]) / np.sqrt(np.clip(1 - (X[:, 1]/X[:, 2])**2, 1e-6, None)),
    },
    {
        "name": "I.18.4",
        "formula": "(m1*r1+m2*r2)/(m1+m2)",
        "feature_names": ["m1", "m2", "r1", "r2"],
        "bounds": [(1.0, 5.0)] * 4,
        "fn": lambda X: (X[:, 0]*X[:, 2] + X[:, 1]*X[:, 3]) / (X[:, 0] + X[:, 1]),
    },
    {
        "name": "I.34.1",
        "formula": "omega_0/(1-v/c)",
        "feature_names": ["omega_0", "v", "c"],
        "bounds": [(1.0, 5.0)] * 3,
        "fn": lambda X: X[:, 0] / (1 - X[:, 1]/X[:, 2]),
    },
    {
        "name": "I.41.16",
        "formula": "h*omega^3/(pi^2*c^3*(exp(h*omega/(k*T))-1))",
        "feature_names": ["h", "omega", "c", "k", "T"],
        "bounds": [(1.0, 2.0)] * 5,
        "fn": lambda X: X[:, 0]*X[:, 1]**3 / (np.pi**2 * X[:, 2]**3 * (np.exp(np.clip(X[:, 0]*X[:, 1]/(X[:, 3]*X[:, 4]), -50, 50)) - 1)),
    },
    {
        "name": "II.11.3",
        "formula": "q*Ef/(m*(omega_0^2-omega^2))",
        "feature_names": ["q", "Ef", "m", "omega_0", "omega"],
        "bounds": [(1.0, 3.0)] * 5,
        "fn": lambda X: X[:, 0]*X[:, 1] / (X[:, 2] * np.clip(X[:, 3]**2 - X[:, 4]**2, 1e-6, None)),
    },
    {
        "name": "II.11.27",
        "formula": "n*alpha/(1-n*alpha/3)",
        "feature_names": ["n", "alpha"],
        "bounds": [(0.0, 0.9), (0.0, 0.9)],
        "fn": lambda X: X[:, 0]*X[:, 1] / np.clip(1 - X[:, 0]*X[:, 1]/3, 1e-6, None),
    },
    {
        "name": "II.34.2a",
        "formula": "q*v/(2*pi*r)",
        "feature_names": ["q", "v", "r"],
        "bounds": [(1.0, 5.0)] * 3,
        "fn": lambda X: X[:, 0]*X[:, 1] / (2*np.pi*X[:, 2]),
    },
    {
        "name": "III.4.33",
        "formula": "h*omega/(exp(h*omega/(k*T))-1)",
        "feature_names": ["h", "omega", "k", "T"],
        "bounds": [(1.0, 2.0)] * 4,
        "fn": lambda X: X[:, 0]*X[:, 1] / (np.exp(np.clip(X[:, 0]*X[:, 1]/(X[:, 2]*X[:, 3]), -50, 50)) - 1),
    },
    {
        "name": "I.26.2",
        "formula": "arcsin(n*sin(theta2))",
        "feature_names": ["n", "theta2"],
        "bounds": [(1.0, 2.0), (0.0, np.pi/4)],
        "fn": lambda X: np.arcsin(np.clip(X[:, 0]*np.sin(X[:, 1]), -1, 1)),
    },
    {
        "name": "I.34.14",
        "formula": "omega_0*(1+v/c)/sqrt(1-v^2/c^2)",
        "feature_names": ["omega_0", "v", "c"],
        "bounds": [(1.0, 3.0), (0.1, 0.9), (1.0, 3.0)],
        "fn": lambda X: X[:, 0]*(1+X[:, 1]/X[:, 2]) / np.sqrt(np.clip(1-(X[:, 1]/X[:, 2])**2, 1e-9, None)),
    },
    {
        "name": "I.43.31",
        "formula": "mu*kb*T",
        "feature_names": ["mu", "kb", "T"],
        "bounds": [(1.0, 5.0)] * 3,
        "fn": lambda X: X[:, 0]*X[:, 1]*X[:, 2],
    },
    {
        "name": "II.2.42",
        "formula": "kappa*(T2-T1)*A/d",
        "feature_names": ["kappa", "T2", "T1", "A", "d"],
        "bounds": [(1.0, 5.0)] * 5,
        "fn": lambda X: X[:, 0]*(X[:, 1]-X[:, 2])*X[:, 3]/X[:, 4],
    },
    {
        "name": "I.50.26",
        "formula": "x1*(cos(omega*t)-1)+x2*sin(omega*t)",
        "feature_names": ["x1", "x2", "omega", "t"],
        "bounds": [(1.0, 3.0), (1.0, 3.0), (1.0, 3.0), (0.0, 3.0)],
        "fn": lambda X: X[:, 0]*(np.cos(X[:, 2]*X[:, 3])-1) + X[:, 1]*np.sin(X[:, 2]*X[:, 3]),
    },
    {
        "name": "I.37.4",
        "formula": "I1+I2+2*sqrt(I1*I2)*cos(delta)",
        "feature_names": ["I1", "I2", "delta"],
        "bounds": [(1.0, 5.0), (1.0, 5.0), (0.0, np.pi)],
        "fn": lambda X: X[:, 0]+X[:, 1]+2*np.sqrt(X[:, 0]*X[:, 1])*np.cos(X[:, 2]),
    },
    {
        "name": "II.11.17",
        "formula": "n0*exp(-m*g*x/(kb*T))",
        "feature_names": ["n0", "m", "g", "x", "kb", "T"],
        "bounds": [(1.0, 5.0)] * 6,
        "fn": lambda X: X[:, 0]*np.exp(-X[:, 1]*X[:, 2]*X[:, 3]/(X[:, 4]*X[:, 5])),
    },
    {
        "name": "I.14.4",
        "formula": "0.5*k*(x1-x2)^2",
        "feature_names": ["k", "x1", "x2"],
        "bounds": [(1.0, 5.0)] * 3,
        "fn": lambda X: 0.5*X[:, 0]*(X[:, 1]-X[:, 2])**2,
    },
]


def list_feynman() -> list[dict]:
    """List available Feynman benchmark equations.

    Returns
    -------
    list of dict with keys 'name' and 'formula'
    """
    return [{"name": e["name"], "formula": e["formula"]} for e in _FEYNMAN_REGISTRY]


def load_feynman(name: str, n_samples: int = 500, seed: int = 0) -> FeynmanBenchmark:
    """Load a Feynman benchmark by equation name.

    Data is generated analytically using LHS sampling within specified bounds.

    Parameters
    ----------
    name : str
        Equation name, e.g. 'I.6.20'. Use list_feynman() to see available.
    n_samples : int, default 500
    seed : int, default 0

    Returns
    -------
    FeynmanBenchmark
    """
    entry = next((e for e in _FEYNMAN_REGISTRY if e["name"] == name), None)
    if entry is None:
        available = [e["name"] for e in _FEYNMAN_REGISTRY]
        raise ValueError(f"Unknown Feynman equation '{name}'. Available: {available}")
    rng = np.random.default_rng(seed)
    bounds = entry["bounds"]
    d = len(bounds)
    # LHS sampling
    X = np.empty((n_samples, d))
    for j, (lo, hi) in enumerate(bounds):
        perm = rng.permutation(n_samples)
        X[:, j] = lo + (perm + rng.uniform(0, 1, n_samples)) / n_samples * (hi - lo)
    y = entry["fn"](X).astype(float)
    mask = np.isfinite(y)
    return FeynmanBenchmark(
        X=X[mask],
        y=y[mask],
        name=entry["name"],
        formula=entry["formula"],
        feature_names=entry["feature_names"],
        n_samples=int(mask.sum()),
    )
