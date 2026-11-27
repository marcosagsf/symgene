"""
Example 12: LLM Meta-Optimizer — OPRO-style auto-tuning (Phase 4)
==================================================================
Demonstrates LLMMetaOptimizer: after each MGGP run the LLM reads a
Result Card (fitness, plateau generation, n_genes, val R²) and proposes
improved hyperparameters for the next run, accumulating a history of
attempts to avoid regression (Yang et al., 2023 — OPRO).

Requirements:
    pip install symgene[llm]
    export ANTHROPIC_API_KEY=sk-ant-...   # or OPENAI_API_KEY
"""

import numpy as np
from symgene import SymGeneRegressor
from symgene.llm import LLMClient
from symgene.llm.meta_optimizer import LLMMetaOptimizer


def main(provider: str = "anthropic", model: str = "claude-haiku-4-5-20251001",
         n_iterations: int = 3):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 3))
    y = X[:, 0]**2 + np.sin(X[:, 1]) + 0.5 * X[:, 2]
    X_train, y_train = X[:80], y[:80]
    X_val, y_val     = X[80:], y[80:]

    client = LLMClient(provider=provider, model=model)
    meta = LLMMetaOptimizer(client=client)

    config = {"n_genes": 4, "pop_size": 50, "n_gen": 30}
    print("=== LLM Meta-Optimizer — 3-iteration auto-tuning ===\n")

    for i in range(1, n_iterations + 1):
        print(f"--- Iteration {i} ---")
        print(f"  Config: {config}")

        reg = SymGeneRegressor(
            n_genes=config.get("n_genes", 4),
            pop_size=config.get("pop_size", 50),
            n_gen=config.get("n_gen", 30),
            seed=i,
            verbose=0,
        )
        reg.fit(X_train, y_train, X_val=X_val, y_val=y_val)

        # Access the underlying SymGeneResult for meta-optimizer
        result = reg._result  # SymGeneResult dict

        config = meta.suggest(result, config, domain_description="3-feature synthetic regression")
        print(f"  Diagnosis: {meta.last_diagnosis}")
        print(f"  Next config: {config}\n")

    print("Done — history of", len(meta._history), "attempts accumulated.")


if __name__ == "__main__":
    import sys
    provider = sys.argv[1] if len(sys.argv) > 1 else "anthropic"
    main(provider=provider)
