"""Tests for LLMMetaOptimizer."""
import json
import pytest
from unittest.mock import MagicMock
from symgene.llm.meta_optimizer import LLMMetaOptimizer


@pytest.fixture
def mock_client():
    client = MagicMock()
    client.complete.return_value = json.dumps({
        "params": {"n_genes": 12, "pop_size": 150, "n_gen": 300},
        "diagnosis": "Underfitting: increase genes and population."
    })
    return client


@pytest.fixture
def mock_pop_result():
    result = MagicMock()
    result.history_ = [
        {"gen": i, "train_mse": 1.0 / (i + 1), "val_r2": 0.5 + i * 0.01}
        for i in range(20)
    ]
    result.best_fitness_ = 0.05
    result.n_genes_ = 8
    del result.items  # single PopulationResult, not a dict of populations
    return result


def test_suggest_returns_dict(mock_client, mock_pop_result):
    meta = LLMMetaOptimizer(client=mock_client)
    config = {"n_genes": 8, "pop_size": 100, "n_gen": 200}
    result = meta.suggest(mock_pop_result, config)
    assert isinstance(result, dict)
    assert "n_genes" in result
    assert result["n_genes"] == 12


def test_suggest_sets_last_diagnosis(mock_client, mock_pop_result):
    meta = LLMMetaOptimizer(client=mock_client)
    meta.suggest(mock_pop_result, {"n_genes": 8})
    assert "Underfitting" in meta.last_diagnosis


def test_suggest_validates_types(mock_client, mock_pop_result):
    mock_client.complete.return_value = json.dumps({
        "params": {"n_genes": "10", "pop_size": 9999, "cxpb": 1.5},
        "diagnosis": "test"
    })
    meta = LLMMetaOptimizer(client=mock_client)
    result = meta.suggest(mock_pop_result, {"n_genes": 8})
    # n_genes cast to int
    assert isinstance(result.get("n_genes"), int)
    # pop_size clamped at 500
    assert result.get("pop_size", 500) <= 500
    # cxpb clamped at 1.0
    assert result.get("cxpb", 1.0) <= 1.0


def test_suggest_fallback_on_bad_json(mock_pop_result):
    client = MagicMock()
    client.complete.return_value = "NOT VALID JSON {{{"
    meta = LLMMetaOptimizer(client=client, max_retries=2)
    config = {"n_genes": 8}
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = meta.suggest(mock_pop_result, config)
    assert result == config
    assert any("failed to parse" in str(warn.message) for warn in w)


def test_history_accumulates(mock_client, mock_pop_result):
    meta = LLMMetaOptimizer(client=mock_client)
    meta.suggest(mock_pop_result, {"n_genes": 8})
    meta.suggest(mock_pop_result, {"n_genes": 12})
    assert len(meta._history) == 2
