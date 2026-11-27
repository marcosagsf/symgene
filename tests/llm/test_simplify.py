"""Tests for LLM expression simplifier."""
import pytest
from unittest.mock import MagicMock
from symgene.llm.simplify import simplify_expression


def test_simplify_returns_string():
    client = MagicMock()
    client.complete.return_value = "x**2 + 1"
    result = simplify_expression("x^{2} + 1", client=client)
    assert isinstance(result, str)
    assert result == "x**2 + 1"


def test_simplify_fallback_on_error():
    client = MagicMock()
    client.complete.side_effect = RuntimeError("API error")
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = simplify_expression("x^2", client=client)
    assert result == "x^2"
    assert any("failed" in str(warn.message).lower() for warn in w)
