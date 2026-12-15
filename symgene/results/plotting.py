"""Plotting helpers for :class:`PopulationResult`.

Each function takes a ``PopulationResult`` (and optional ``ax``) and draws a
diagnostic figure. Kept separate from the result container so the matplotlib
code does not bloat the core class and can be exercised in isolation.

All functions honour the matplotlib backend: when ``ax`` is not supplied they
create their own figure and only call ``plt.show()`` on an interactive
backend (never under ``agg``).
"""
from __future__ import annotations
from typing import Any

import numpy as np


def _maybe_show(created: bool) -> None:
    """Call tight_layout + show only if we created the figure and the
    backend is interactive."""
    if not created:
        return
    import matplotlib
    import matplotlib.pyplot as plt
    if matplotlib.get_backend().lower() != "agg":
        plt.tight_layout()
        plt.show()


def plot_convergence(result: Any, ax: Any = None) -> None:
    import matplotlib.pyplot as plt
    gens = [h["gen"] for h in result.history_]
    fitness = [h["train_mse"] for h in result.history_]
    created = ax is None
    _, ax_ = plt.subplots() if created else (None, ax)
    ax_.plot(gens, fitness, label="train_mse")
    if result.history_ and any("val_r2" in h for h in result.history_):
        val_r2: list[Any] = [h.get("val_r2") for h in result.history_]
        ax2 = ax_.twinx()
        ax2.plot(gens, val_r2, color="orange", label="val_r2")
        ax2.set_ylabel("val R²")
    ax_.set_xlabel("Generation")
    ax_.set_ylabel("Train MSE")
    ax_.set_title(f"Convergence — {result._pop.name}")
    _maybe_show(created)


def plot_prediction(result: Any, X: np.ndarray, y: np.ndarray, ax: Any = None) -> None:
    import matplotlib.pyplot as plt
    y_pred = result.predict(X)
    created = ax is None
    _, ax_ = plt.subplots() if created else (None, ax)
    ax_.scatter(y, y_pred, alpha=0.5, s=10)
    lims = [min(y.min(), y_pred.min()), max(y.max(), y_pred.max())]
    ax_.plot(lims, lims, "r--", linewidth=1)
    ax_.set_xlabel("y true"); ax_.set_ylabel("y pred")
    ax_.set_title(f"Prediction — {result._pop.name}")
    _maybe_show(created)


def plot_pareto(result: Any, X: np.ndarray, y: np.ndarray, ax: Any = None) -> None:
    import matplotlib.pyplot as plt
    from symgene.metrics.regression import mse as mse_fn
    hof = list(result._pop._hof)
    complexities, errors = [], []
    for ind in hof:
        c = sum(len(g) for g in ind)
        y_pred = result._evolver._predict_individual(ind, result._pop, X)
        e = mse_fn(y, y_pred) if y_pred is not None else 1e9
        complexities.append(c); errors.append(e)

    front_idx = result._pareto_front_indices(complexities, errors)
    created = ax is None
    _, ax_ = plt.subplots() if created else (None, ax)
    ax_.scatter(complexities, errors, alpha=0.5, s=20, label="HOF")
    fx = [complexities[i] for i in front_idx]
    fy = [errors[i] for i in front_idx]
    ax_.scatter(fx, fy, color="red", s=40, zorder=5, label="Pareto front")
    ax_.set_xlabel("Complexity (nodes)"); ax_.set_ylabel("MSE")
    ax_.set_title(f"Pareto Front — {result._pop.name}")
    ax_.legend()
    _maybe_show(created)


def plot_expression_tree(result: Any, gene_idx: int = 0, ax: Any = None) -> None:
    from symgene.visualization.expression import plot_tree
    ind = result.best_individual_
    if ind is None or len(ind) == 0:
        return
    gene_idx = min(gene_idx, len(ind) - 1)
    plot_tree(
        ind[gene_idx],
        feature_names=result._pop.pset.feature_names,
        ax=ax,
        title=f"Gene {gene_idx + 1} — {result._pop.name}",
    )


def plot_gene_weights(result: Any, ax: Any = None) -> None:
    from symgene.visualization.population_stats import plot_gene_weights as _plot
    weights = result.gene_weights_
    if weights is None:
        weights = result.coefficients_
    if weights is not None:
        _plot(weights, pop_name=result._pop.name, ax=ax)


def plot_feature_importances(result: Any, ax: Any = None) -> None:
    import matplotlib.pyplot as plt
    importances = result.feature_importances_
    if importances is None:
        return
    feature_names = result._pop.pset.feature_names
    created = ax is None
    _, ax_ = plt.subplots() if created else (None, ax)
    y_pos = np.arange(len(feature_names))
    ax_.barh(y_pos, importances)
    ax_.set_yticks(y_pos)
    ax_.set_yticklabels(feature_names)
    ax_.set_xlabel("Importance")
    ax_.set_title(f"Feature Importances — {result._pop.name}")
    _maybe_show(created)


def plot_evolution(result: Any, figsize=None, title=None, log_scale=False, ax: Any = None) -> Any:
    import matplotlib.pyplot as plt
    gens = [h["gen"] for h in result.history_]
    train_fitness = [h["train_mse"] for h in result.history_]
    created = ax is None
    _, ax_ = plt.subplots(figsize=figsize) if created else (None, ax)
    ax_.plot(gens, train_fitness, label="train MSE")
    has_val = any("val_r2" in h and h["val_r2"] is not None for h in result.history_)
    if has_val:
        val_r2 = [h.get("val_r2") for h in result.history_]
        ax2 = ax_.twinx()
        ax2.plot(gens, val_r2, color="orange", linestyle="--", label="val R²")
        ax2.set_ylabel("val R²")
        ax2.legend(loc="upper right")
    if len(train_fitness) > 5:
        best_gen = int(np.argmin(train_fitness))
        if best_gen < len(gens) - 3:
            ax_.axvline(gens[best_gen], color="red", linestyle=":", linewidth=1,
                        label=f"best gen {gens[best_gen]}")
    if log_scale:
        ax_.set_yscale("log")
    ax_.set_xlabel("Generation")
    ax_.set_ylabel("Train MSE")
    ax_.set_title(title or f"Evolution — {result._pop.name}")
    ax_.legend(loc="upper right")
    _maybe_show(created)
    return ax_
