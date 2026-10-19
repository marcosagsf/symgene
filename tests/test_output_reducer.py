import numpy as np
from symgene import PrimitiveSet, Population, FitnessEvaluator
from symgene.metrics.regression import mse

def test_output_reducer_applied_in_fit():
    pset = PrimitiveSet(n_inputs=2, feature_names=["A", "B"])
    pset.add_custom(lambda a, b: np.asarray(a) + np.asarray(b), 2, "vadd")
    reducer = lambda v: np.sum(np.asarray(v, dtype=float), axis=-1)  # reduz no eixo -1 (modo batched 3D)
    pop = Population(name="T", pset=pset, n_genes=1, pop_size=5, tree_min=1,
                     tree_max=5, height_max=3, tree_init_max=2, combiner="linear",
                     output_reducer=reducer,
                     fitness=FitnessEvaluator(metric=mse))
    pop.initialize(seed=0)
    X = np.random.rand(10, 2, 3)   # 10 amostras, 2 campos, vetor 3
    y = np.random.rand(10)
    pop.evaluate(X, y)
    assert pop.best is not None

from symgene import SymGeneEvolver

def test_predict_individual_uses_reducer():
    pset = PrimitiveSet(n_inputs=2, feature_names=["A", "B"])
    pset.add_custom(lambda a, b: np.asarray(a) + np.asarray(b), 2, "vadd")
    reducer = lambda v: np.sum(np.asarray(v, dtype=float), axis=-1)  # reduz no eixo -1 (modo batched 3D)
    pop = Population(name="T", pset=pset, n_genes=1, pop_size=5, tree_min=1,
                     tree_max=5, height_max=3, tree_init_max=2, combiner="linear",
                     output_reducer=reducer, fitness=FitnessEvaluator(metric=mse))
    ev = SymGeneEvolver(populations=[pop], n_gen=1, seed=0, verbose=0)
    X = np.random.rand(8, 2, 3); y = {"T": np.random.rand(8)}
    res = ev.fit(X, y=y)
    pred = res["T"].predict(X)
    assert pred is not None and len(pred) == 8
