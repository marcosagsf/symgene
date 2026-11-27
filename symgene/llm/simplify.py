"""LLM-assisted symbolic expression simplification."""
from __future__ import annotations
import warnings
from typing import Any


_SYSTEM_PROMPT = """You are an expert in symbolic mathematics and physics.
You will receive a SymPy expression and domain context. Your task is to:
1. Identify if the expression can be simplified or rewritten more cleanly
2. Return a simplified SymPy-compatible expression string

Respond with ONLY the simplified expression as a Python string compatible with
sympy.sympify(). No markdown, no explanation. If you cannot simplify it,
return the original expression exactly as given."""


def simplify_expression(
    latex_expr: str,
    client: Any,
    domain_description: str = "not provided",
    target_name: str = "y",
    feature_names: list[str] | None = None,
) -> str:
    """Use LLM to simplify or rewrite a symbolic expression.

    Parameters
    ----------
    latex_expr : str
        LaTeX or string representation of the expression.
    client : LLMClient
        Configured LLM client from symgene.llm.
    domain_description : str
        Natural-language description of the modeled phenomenon.
    target_name : str
        Name of the target variable.
    feature_names : list of str, optional
        Names of input features.

    Returns
    -------
    str
        Simplified expression string (sympy-compatible), or original if
        simplification fails.
    """
    feat_str = ", ".join(feature_names) if feature_names else "unknown"
    prompt = (
        f"Domain: {domain_description}\n"
        f"Target variable: {target_name}\n"
        f"Input features: {feat_str}\n\n"
        f"Expression:\n{latex_expr}\n\n"
        "Return a simplified sympy-compatible expression. No markdown."
    )
    try:
        result = client.complete(prompt, system=_SYSTEM_PROMPT)
        return result.strip()
    except Exception as exc:
        warnings.warn(
            f"simplify_expression() LLM call failed ({exc}); "
            "returning original.",
            UserWarning,
            stacklevel=2,
        )
        return latex_expr
