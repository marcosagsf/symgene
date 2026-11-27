"""Example 08: Compare MGGP vs MLP as surrogate on Ackley 2D.

Benchmarks two surrogate models (MGGP via SymGeneSurrogate, MLP via
MLPSurrogate) on the same optimization problem with the same LHS budget,
comparing surrogate R², PSO solution quality, and time to train.

Run:
    python examples/08_surrogate_comparison.py
"""
import time
import numpy as np
from sklearn.metrics import r2_score

from symgene import SymGeneRegressor
from symgene.surrogate.mggp_surrogate import SymGeneSurrogate
from symgene.surrogate.mlp_surrogate import MLPSurrogate
from symgene.benchmarks.optimization import ackley_2d
from symgene.optimization.pso import PSOOptimizer


def main():
    bench = ackley_2d()
    print(f"Benchmark : {bench.name}")
    print(f"Formula   : {bench.formula}")
    print(f"x_opt     : {bench.x_opt}  |  f_opt={bench.f_opt}")

    n_samples = 40
    seed = 42
    results = {}

    # ── Shared PSO optimizer ────────────────────────────────────────────────
    optimizer = PSOOptimizer(n_particles=30, n_iter=100, verbose=0, seed=seed)

    # ── MGGP surrogate ──────────────────────────────────────────────────────
    regressor = SymGeneRegressor(
        n_genes=4,
        pop_size=40,
        n_gen=30,
        primitives=["add", "sub", "mul", "exp", "cos", "sin"],
        feature_names=["x1", "x2"],
        seed=seed,
        verbose=0,
    )
    mggp_surrogate = SymGeneSurrogate(
        regressor=regressor,
        optimizer=optimizer,
        n_samples=n_samples,
        seed=seed,
    )

    # ── MLP surrogate ───────────────────────────────────────────────────────
    mlp_surrogate = MLPSurrogate(
        optimizer=optimizer,
        hidden_layer_sizes=(64, 32),
        max_iter=500,
        n_samples=n_samples,
        seed=seed,
    )

    surrogates = {
        "MGGP": mggp_surrogate,
        "MLP":  mlp_surrogate,
    }

    # ── Held-out test set (same for both) ───────────────────────────────────
    rng = np.random.default_rng(seed + 1)
    lo = np.array([b[0] for b in bench.bounds])
    hi = np.array([b[1] for b in bench.bounds])
    X_test = rng.uniform(lo, hi, size=(100, 2))
    y_test = np.array([bench.fn(x) for x in X_test])

    # ── Run each surrogate ──────────────────────────────────────────────────
    for name, surrogate in surrogates.items():
        t0 = time.time()
        sr = surrogate.optimize(bench.fn, bench.bounds)
        elapsed = time.time() - t0

        y_pred = surrogate.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        dist = float(np.linalg.norm(sr.x_best - bench.x_opt))

        results[name] = dict(r2=r2, f_true=sr.f_true, dist=dist, time=elapsed,
                             x_best=sr.x_best)

        print(f"\n{name}:")
        print(f"  x_best         = {np.round(sr.x_best, 4)}")
        print(f"  f_true(x_best) = {sr.f_true:.4f}  (optimum={bench.f_opt})")
        print(f"  dist_to_opt    = {dist:.4f}")
        print(f"  surrogate R²   = {r2:.3f}")
        print(f"  time           = {elapsed:.1f}s")

    # ── Summary table ───────────────────────────────────────────────────────
    print("\n--- Summary Table ---")
    print(f"{'Model':<8} {'R²':>6} {'f_true':>8} {'dist':>8} {'time(s)':>8}")
    for name, r in results.items():
        print(f"{name:<8} {r['r2']:>6.3f} {r['f_true']:>8.4f} "
              f"{r['dist']:>8.4f} {r['time']:>8.1f}")


if __name__ == "__main__":
    main()
