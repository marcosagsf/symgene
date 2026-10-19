import numpy as np
from symgene import PrimitiveSet, Population, FitnessEvaluator
from symgene.metrics.regression import mse

def test_output_reducer_applied_in_fit():
    pset = PrimitiveSet(n_inputs=2, feature_names=["A", "B"])
    pset.add_custom(lambda a, b: np.asarray(a) + np.asarray(b), 2, "vadd")
    reducer = lambda v: float(np.sum(v))
    pop = Population(name="T", pset=pset, n_genes=1, pop_size=5, tree_min=1,
                     tree_max=5, height_max=3, tree_init_max=2, combiner="linear",
                     output_reducer=reducer,
                     fitness=FitnessEvaluator(metric=mse))
    pop.initialize(seed=0)
    X = np.random.rand(10, 2, 3)   # 10 amostras, 2 campos, vetor 3
    y = np.random.rand(10)
    pop.evaluate(X, y)
    assert pop.best is not None
