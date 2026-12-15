"""Symbolic export helpers for :class:`PopulationResult`.

These functions take a ``PopulationResult`` and build SymPy / LaTeX
representations of the best individual. They are kept separate from the
result container so the (large) export logic can be tested and maintained in
isolation.
"""
from __future__ import annotations
import warnings
from typing import Any

import deap.gp as gp


def gene_sympy(result: Any) -> list[Any]:
    """Convert each gene tree of the best individual to a SymPy expression.

    Returns one SymPy expression per gene (the raw building blocks, *without*
    the combiner weights). Returns an empty list if the best individual is
    ``None``. Entries are ``None`` for genes containing a primitive without a
    ``sympy_fn``.

    Warns
    -----
    UserWarning
        If any primitive lacks a ``sympy_fn`` mapping.
    """
    import sympy as sp

    ind = result.best_individual_
    if ind is None:
        return []

    registry = result._pop.pset.sympy_registry()
    feature_names = result._pop.pset.feature_names
    sym_vars = {name: sp.Symbol(name) for name in feature_names}

    def _eval(nodes, idx):
        node = nodes[idx]
        if isinstance(node, gp.Primitive):
            sfn = registry.get(node.name)
            args = []
            next_idx = idx + 1
            for _ in range(node.arity):
                arg, next_idx = _eval(nodes, next_idx)
                args.append(arg)
            if sfn is None:
                warnings.warn(
                    f"Primitive '{node.name}' has no sympy_fn. "
                    "Provide sympy_fn in add_custom() to enable to_sympy().",
                    UserWarning,
                    stacklevel=4,
                )
                return None, next_idx
            if any(a is None for a in args):
                return None, next_idx
            return sfn(*args), next_idx
        else:
            # Argument terminals: DEAP keeps Terminal.name as 'ARG0' but
            # stores the (renamed) feature name in .value. Ephemeral
            # constants store their numeric value in .value.
            value = getattr(node, "value", node.name)
            if isinstance(value, str):
                return sym_vars.get(value, sp.Symbol(value)), idx + 1
            try:
                return sp.Float(float(value)), idx + 1
            except (TypeError, ValueError):
                return sp.Symbol(str(node.name)), idx + 1

    exprs = []
    for gene in ind:
        expr, _ = _eval(list(gene), 0)
        exprs.append(expr)
    return exprs


def to_sympy(result: Any) -> Any:
    """Return the fitted model as a single SymPy expression.

    Combines the gene trees exactly as the combiner does numerically —
    including the intercept, fitted coefficients, polynomial cross-terms
    (when ``regression_degree > 1``), and any feature scaling — so the
    returned expression evaluates to the same values as ``predict``.

    Returns ``None`` if the best individual is ``None`` or the expression
    cannot be built (e.g. a primitive without a ``sympy_fn``).
    """
    try:
        ind = result.best_individual_
        if ind is None:
            return None
        gene_exprs = gene_sympy(result)
        if not gene_exprs or any(e is None for e in gene_exprs):
            return None
        combiner = getattr(ind, "_combiner", None)
        if combiner is None or not hasattr(combiner, "symbolic"):
            import sympy as sp
            return sp.Add(*gene_exprs)
        return combiner.symbolic(gene_exprs)
    except Exception as exc:
        warnings.warn(
            f"to_sympy() failed ({type(exc).__name__}: {exc}); returning None.",
            UserWarning,
            stacklevel=2,
        )
        return None


def to_latex(result: Any) -> str:
    """LaTeX string of the fitted model (see :func:`to_sympy`).

    Falls back to ``result.best_expression_`` if the model cannot be
    converted to SymPy.
    """
    try:
        import sympy
        expr = to_sympy(result)
        if expr is not None:
            latex = sympy.latex(expr)
            if latex:
                return latex
    except Exception as exc:
        warnings.warn(
            f"to_latex() failed ({type(exc).__name__}: {exc}); "
            "falling back to best_expression_.",
            UserWarning,
            stacklevel=2,
        )
    return result.best_expression_
