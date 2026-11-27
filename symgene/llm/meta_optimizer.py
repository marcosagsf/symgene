"""LLM Meta-Optimizer: auto-tunes MGGP hyperparameters using LLM (Phase 4).

Implements OPRO-style optimization: pass history of attempts to LLM,
get JSON config suggestion back.
"""
from __future__ import annotations
import json
import warnings
from typing import Any


_DEFAULT_SCHEMA = {
    "n_genes": {"type": int, "min": 2, "max": 30},
    "pop_size": {"type": int, "min": 20, "max": 500},
    "n_gen": {"type": int, "min": 10, "max": 1000},
    "cxpb": {"type": float, "min": 0.0, "max": 1.0},
    "mutpb": {"type": float, "min": 0.0, "max": 1.0},
    "tree_max": {"type": int, "min": 2, "max": 10},
}

_SYSTEM_PROMPT = """You are an expert in genetic programming and symbolic regression.
Your task is to suggest hyperparameters for a Multi-Gene Genetic Programming (MGGP) run.
Based on the result card and history of previous attempts, identify the issue
(overfitting, underfitting, bloat, premature convergence, or plateau) and
suggest better hyperparameters for the next run.

Respond ONLY with a valid JSON object. No markdown, no explanation outside the JSON.
The JSON must have a "params" key with the hyperparameter values, and a "diagnosis" key
with a one-sentence diagnosis.

Example response:
{"params": {"n_genes": 10, "pop_size": 150, "n_gen": 300}, "diagnosis": "Model is underfitting; increasing genes and population."}
"""


class LLMMetaOptimizer:
    """LLM-guided hyperparameter optimizer for MGGP (OPRO-style).

    After each MGGP run, reads a structured Result Card and suggests
    improved hyperparameters for the next run. Passes history of all
    previous attempts so the LLM avoids regression.

    Parameters
    ----------
    client : LLMClient
        Configured LLM client from symgene.llm.
    max_retries : int, default 3
        Retries on JSON parse failure.

    Examples
    --------
    >>> from symgene.llm import LLMClient
    >>> from symgene.llm.meta_optimizer import LLMMetaOptimizer
    >>> client = LLMClient(provider="anthropic", model="claude-haiku-4-5-20251001")
    >>> meta = LLMMetaOptimizer(client=client)
    >>> new_cfg = meta.suggest(result, current_config)
    >>> print(meta.last_diagnosis)
    """

    def __init__(self, client: Any, max_retries: int = 3):
        self.client = client
        self.max_retries = max_retries
        self._history: list[dict] = []
        self.last_diagnosis: str = ""

    def suggest(
        self,
        result: Any,
        current_config: dict[str, Any],
        domain_description: str = "symbolic regression",
    ) -> dict[str, Any]:
        """Suggest new hyperparameters based on current result.

        Parameters
        ----------
        result : SymGeneResult or PopulationResult
            Result from previous MGGP run.
        current_config : dict
            Current hyperparameter configuration.
        domain_description : str
            Natural-language description of the problem.

        Returns
        -------
        dict
            Validated hyperparameter suggestions (only keys present in
            current_config or _DEFAULT_SCHEMA are returned).
        """
        card = self._build_result_card(result, current_config)
        self._history.append({"config": current_config, "card": card})
        prompt = self._build_prompt(card, domain_description)

        for attempt in range(self.max_retries):
            try:
                raw = self.client.complete(prompt, system=_SYSTEM_PROMPT)
                parsed = json.loads(raw.strip())
                params = parsed.get("params", {})
                self.last_diagnosis = parsed.get("diagnosis", "")
                validated = self._validate(params, current_config)
                return validated
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                if attempt == self.max_retries - 1:
                    warnings.warn(
                        f"LLMMetaOptimizer: failed to parse LLM response after "
                        f"{self.max_retries} attempts ({exc}). Returning current config.",
                        UserWarning,
                        stacklevel=2,
                    )
                    return dict(current_config)

        return dict(current_config)

    def _build_result_card(self, result: Any, config: dict) -> dict:
        """Extract key metrics from a SymGeneResult or PopulationResult."""
        card: dict[str, Any] = {"config": config}
        try:
            # SymGeneResult is a dict of PopulationResult
            if hasattr(result, "items"):
                for name, pop_result in result.items():
                    h = pop_result.history_ or []
                    best_fitness = pop_result.best_fitness_
                    plateau_gen = self._detect_plateau(h)
                    card[name] = {
                        "best_fitness": float(best_fitness),
                        "n_gens_run": len(h),
                        "plateau_gen": plateau_gen,
                        "n_genes": pop_result.n_genes_,
                    }
                    if h and "val_r2" in h[-1] and h[-1]["val_r2"] is not None:
                        card[name]["val_r2"] = float(h[-1]["val_r2"])
                    if h and "train_mse" in h[-1] and h[-1]["train_mse"] is not None:
                        card[name]["train_mse"] = float(h[-1]["train_mse"])
            else:
                # Single PopulationResult
                h = result.history_ or []
                card["population"] = {
                    "best_fitness": float(result.best_fitness_),
                    "n_gens_run": len(h),
                    "plateau_gen": self._detect_plateau(h),
                    "n_genes": result.n_genes_,
                }
        except Exception as exc:
            warnings.warn(f"LLMMetaOptimizer: could not extract result card: {exc}",
                          UserWarning, stacklevel=3)
        return card

    def _build_prompt(self, card: dict, domain: str) -> str:
        history_str = json.dumps(self._history[:-1][-5:], indent=2) if len(self._history) > 1 else "[]"
        return (
            f"Domain: {domain}\n\n"
            f"Current result card:\n{json.dumps(card, indent=2)}\n\n"
            f"Previous attempts (last 5):\n{history_str}\n\n"
            "Suggest improved hyperparameters. Return JSON only."
        )

    def _validate(self, params: dict, reference: dict) -> dict:
        """Validate and clamp suggested params using schema and reference config."""
        valid = {}
        for key, val in params.items():
            if key not in _DEFAULT_SCHEMA and key not in reference:
                continue
            schema = _DEFAULT_SCHEMA.get(key, {})
            expected_type = schema.get("type")
            if expected_type is not None:
                try:
                    val = expected_type(val)
                except (ValueError, TypeError):
                    continue
            lo = schema.get("min")
            hi = schema.get("max")
            if lo is not None and val < lo:
                val = lo
            if hi is not None and val > hi:
                val = hi
            valid[key] = val
        return valid

    @staticmethod
    def _detect_plateau(history: list[dict]) -> int | None:
        """Return generation where fitness stopped improving (last 10 gens)."""
        if len(history) < 10:
            return None
        fitnesses = [h.get("train_mse", float("inf")) for h in history]
        best = min(fitnesses)
        for i, f in enumerate(fitnesses):
            if f <= best * 1.001:
                return history[i].get("gen", i)
        return None
