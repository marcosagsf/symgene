"""Example 06: MGGP on tabular datasets (UCI) vs Ridge baseline.

Shows SymGeneRegressor producing an interpretable symbolic expression with
competitive accuracy compared to Ridge regression on real-world data.

Run:
    python examples/06_tabular_benchmarks.py
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

from symgene import SymGeneRegressor
from symgene.metrics import rmse, nrmse
from symgene.benchmarks.tabular import energy_efficiency, concrete_strength, auto_mpg


def run_benchmark(dataset_name: str, load_fn, n_gen: int = 50, pop_size: int = 50, seed: int = 42):
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    try:
        ds = load_fn()
    except Exception as e:
        print(f"  Skipped (could not load): {e}")
        return

    # 60 / 20 / 20 split: train / val / test
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        ds.X, ds.y, test_size=0.2, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25, random_state=seed
    )

    print(f"  Samples: {ds.n_samples} | Features: {ds.n_features}")
    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # ── Ridge baseline ────────────────────────────────────────────────────────
    ridge = Ridge()
    ridge.fit(X_train, y_train)
    ridge_pred = ridge.predict(X_test)
    ridge_r2    = r2_score(y_test, ridge_pred)
    ridge_nrmse = nrmse(y_test, ridge_pred)
    print(f"  Ridge  — R²={ridge_r2:.3f}  NRMSE={ridge_nrmse:.4f}  RMSE={rmse(y_test, ridge_pred):.3f}")

    # ── MGGP ─────────────────────────────────────────────────────────────────
    regressor = SymGeneRegressor(
        n_genes=6,
        pop_size=pop_size,
        n_gen=n_gen,
        primitives=["add", "sub", "mul", "div", "sin", "cos", "exp", "log"],
        feature_names=ds.feature_names,
        seed=seed,
        verbose=0,
    )
    regressor.fit(X_train, y_train, X_val=X_val, y_val=y_val)

    mggp_pred = regressor.predict(X_test)
    mggp_r2    = r2_score(y_test, mggp_pred)
    mggp_nrmse = nrmse(y_test, mggp_pred)
    print(f"  MGGP   — R²={mggp_r2:.3f}  NRMSE={mggp_nrmse:.4f}  RMSE={rmse(y_test, mggp_pred):.3f}")
    print(f"  Genes used : {regressor.n_genes_}")

    latex = regressor.to_latex()
    preview = latex[:120] + ("..." if len(latex) > 120 else "")
    print(f"  Expression : {preview}")

    return {"dataset": dataset_name, "ridge_r2": ridge_r2, "mggp_r2": mggp_r2}


def main():
    benchmarks = [
        ("Energy Efficiency (UCI)", energy_efficiency, {"n_gen": 30, "pop_size": 40}),
        ("Auto MPG (UCI)",          auto_mpg,           {"n_gen": 30, "pop_size": 40}),
        ("Concrete Strength (UCI)", concrete_strength,  {"n_gen": 30, "pop_size": 40}),
    ]

    results = []
    for name, load_fn, kwargs in benchmarks:
        res = run_benchmark(name, load_fn, **kwargs)
        if res:
            results.append(res)

    if results:
        print(f"\n{'='*60}")
        print("Summary")
        print(f"{'Dataset':<30} {'Ridge R²':>10} {'MGGP R²':>10} {'Delta':>8}")
        print("-" * 62)
        for r in results:
            delta = r["mggp_r2"] - r["ridge_r2"]
            sign  = "+" if delta >= 0 else ""
            print(f"  {r['dataset']:<28} {r['ridge_r2']:>10.3f} {r['mggp_r2']:>10.3f} {sign}{delta:>7.3f}")


if __name__ == "__main__":
    main()
