"""Example 07: Multi-objective MGGP with NSGA-II (accuracy vs. complexity Pareto front).

Shows how to use NSGA2Selection to evolve a Pareto front of models trading off
prediction accuracy against expression complexity. Demonstrates three representative
solutions: maximum accuracy, minimum complexity, and a balanced compromise.
"""
import numpy as np
from symgene import PrimitiveSet, Population, SymGeneEvolver, FitnessEvaluator
from symgene.metrics.regression import mse
from symgene.selection.nsga2 import NSGA2Selection


def main():
    # Simple synthetic dataset: y = x1^2 + sin(x2) + x3
    rng = np.random.default_rng(42)
    n = 200
    X = rng.standard_normal((n, 3))
    y = X[:, 0]**2 + np.sin(X[:, 1]) + X[:, 2]

    X_train, y_train = X[:160], y[:160]
    X_test, y_test = X[160:], y[160:]

    pset = PrimitiveSet(n_inputs=3, feature_names=["x1", "x2", "x3"])
    pset.add_from_catalog(["add", "sub", "mul", "div", "sin", "cos"])

    pop = Population(
        name="demo",
        pset=pset,
        n_genes=5,
        pop_size=60,
        tree_max=60,
        fitness=FitnessEvaluator(metric=mse),
        selection=NSGA2Selection(),
        combiner="ridge",
    )

    evolver = SymGeneEvolver([pop], n_gen=30, seed=42, verbose=1)
    result = evolver.fit(X_train, {"demo": y_train})
    pop_result = result["demo"]

    # Three representative solutions
    best_acc = pop_result.best_by_accuracy()
    best_simple = pop_result.best_by_simplicity(max_error=0.5)
    compromise = pop_result.best_by_pareto(weight=0.5)

    print("\n--- Results ---")
    for label, ind in [("Max accuracy", best_acc),
                        ("Min complexity", best_simple),
                        ("Compromise", compromise)]:
        if ind is None:
            continue
        nodes = sum(len(g) for g in ind)
        print(f"{label:15s} | nodes={nodes:3d} | fitness={ind.fitness.values[0]:.4f}")

    print(f"\nPareto front size: {len(pop_result.pareto_front_)}")
    print(f"\nBest expression (LaTeX):\n  {pop_result.to_latex()[:100]}")


if __name__ == "__main__":
    main()
