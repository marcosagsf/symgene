import random
import numpy as np
import deap.gp as gp
import deap.base as base
import deap.creator as creator
import deap.tools as tools
from typing import Any

from symgene.primitive_set import PrimitiveSet
from symgene.fitness import FitnessEvaluator
from symgene.metrics.regression import mse
from symgene.selection.tournament import TournamentSelection
from symgene.combiners.ridge import RidgeCombiner
from symgene.combiners.lasso import LassoCombiner
from symgene.combiners.linear import LinearCombiner


def _get_combiner(name: str, **kwargs):
    if name == "ridge":
        return RidgeCombiner(**kwargs)
    if name == "lasso":
        return LassoCombiner(**kwargs)
    if name == "linear":
        return LinearCombiner(degree=kwargs.get("degree", 1))
    raise ValueError(f"Unknown combiner: {name}")


def _build_gene_matrix(funcs, X, reducer=None):
    """Monta G (n_amostras, n_genes). Com reducer, aplica-o à saída de cada gene.

    Se X tem 3 dimensões (n_amostras, n_campos, n_pos) -> modo VETORIZADO: cada
    gene é avaliado UMA vez sobre o batch inteiro (campos como arrays
    (n_amostras, n_pos)) e o reducer reduz no último eixo -> (n_amostras,). Isso
    evita o overhead de chamar numpy por amostra. Com X 2D, usa o modo escalar
    por amostra (comportamento padrão, inalterado)."""
    X = np.asarray(X)
    if X.ndim == 3:
        n, nf, p = X.shape
        args = [X[:, j, :] for j in range(nf)]        # cada (n, p)
        cols = []
        for f in funcs:
            out = np.asarray(f(*args), dtype=float)
            if out.ndim == 0:                          # gene constante
                out = np.full((n, p), float(out))
            elif out.ndim == 1 and out.shape[0] == p:  # campo sem eixo de amostra
                out = np.broadcast_to(out, (n, p))
            elif out.shape != (n, p):                  # degenerado -> constante
                out = np.full((n, p), out.reshape(-1)[0] if out.size else 0.0)
            col = reducer(out) if reducer is not None else out.mean(axis=-1)
            cols.append(np.asarray(col, dtype=float).ravel())
        G = np.column_stack(cols)
    else:
        if reducer is None:
            cols = [[f(*row) for row in X] for f in funcs]
        else:
            cols = [[reducer(f(*row)) for row in X] for f in funcs]
        G = np.column_stack(cols)
    if not np.all(np.isfinite(G)):
        G = np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)
    return G


if not hasattr(creator, "SGFitnessMin"):
    creator.create("SGFitnessMin", base.Fitness, weights=(-1.0,))
if not hasattr(creator, "SGGene"):
    creator.create("SGGene", gp.PrimitiveTree, fitness=creator.SGFitnessMin)
if not hasattr(creator, "SGIndividual"):
    creator.create("SGIndividual", list, fitness=creator.SGFitnessMin)


class Population:
    """Single evolutionary population of multi-gene GP individuals.

    Manages the DEAP toolbox, individual initialization, fitness evaluation,
    and scheduling of hyperparameter changes over generations. Multiple
    ``Population`` instances can be combined in a
    :class:`~symgene.SymGeneEvolver` for island-model evolution.

    Parameters
    ----------
    name : str
        Unique identifier for this population. Used as the key in
        :class:`~symgene.SymGeneResult`.
    pset : PrimitiveSet
        Configured primitive set defining the search space.
    n_genes : int
        Initial number of gene trees per individual. Default ``8``.
    n_genes_max : int
        Maximum genes allowed after gene-addition mutations. Default ``30``.
    pop_size : int
        Number of individuals in the population. Default ``100``.
    tree_min : int
        Minimum total node count per individual (soft constraint). Default ``50``.
    tree_max : int
        Maximum total node count per individual (hard constraint). Default ``80``.
    height_max : int
        Maximum tree height used during mutation. Default ``8``.
    tree_init_max : int, optional
        Maximum tree height used during initialization. Defaults to
        ``height_max``.
    combiner : {"ridge", "lasso", "linear"}
        Strategy for combining gene outputs into a single prediction.
        Default ``"ridge"``.
    ridge_alphas : list of float, optional
        Regularization candidates for ``RidgeCombiner``/``LassoCombiner``.
        Default ``[1.0, 5.0, 10.0]``.
    regression_degree : int
        Polynomial degree applied to the gene-output matrix before fitting
        the combiner. Default ``1`` (linear in gene outputs).
    fitness : FitnessEvaluator, optional
        Fitness function wrapper. Defaults to ``FitnessEvaluator(metric=mse)``.
    selection : Any, optional
        Selection operator. Defaults to
        ``TournamentSelection(size=max(2, int(0.05 * pop_size)))``.
    elite_ratio : float
        Fraction of population preserved as elites each generation.
        Default ``0.025``.
    cxpb : float
        Intra-individual crossover probability per pair. Default ``0.975``.
    cxpb_low : float
        Per-gene crossover probability within intra-individual crossover.
        Default ``0.5``.
    mutpb : float
        Overall mutation probability per individual. Default ``0.2``.
    mutpb_low : float
        Per-gene mutation probability within overall mutation. Default ``0.2``.
    mutation_weights : list of float, optional
        Relative weights for the three mutation operators
        ``[point, subtree, gene_add]``. Default ``[1.0, 1.0, 1.2]``.
    schedule : dict, optional
        Generation-based hyperparameter schedule. Example::

            schedule={"cxpb": {100: 0.5, 150: 0.3}}

        sets ``cxpb=0.5`` from generation 100 and ``cxpb=0.3`` from 150.
    n_jobs : int
        Number of parallel workers for per-individual fitness evaluation.
        ``1`` (default) evaluates sequentially. Any other value dispatches
        the population through ``joblib.Parallel``. ``-1`` uses all cores.
    parallel_backend : {"threading", "loky", "multiprocessing"}
        joblib backend used when ``n_jobs != 1``. Default ``"threading"``,
        which shares memory and avoids serialising the primitive set and
        individuals each generation. The fitness loop spends most of its
        time in NumPy/scikit-learn calls that release the GIL, so threads
        give useful speed-ups without pickling overhead. ``"loky"`` uses
        separate processes and can help for very heavy pure-Python
        primitives, at the cost of pickling the population every generation.
    """

    def __init__(
        self,
        name: str,
        pset: PrimitiveSet,
        n_genes: int = 8,
        n_genes_max: int = 30,
        pop_size: int = 100,
        tree_min: int = 50,
        tree_max: int = 80,
        height_max: int = 8,
        tree_init_max: int | None = None,
        combiner: str = "ridge",
        ridge_alphas: list[float] | None = None,
        regression_degree: int = 1,
        fitness: FitnessEvaluator | None = None,
        selection: Any = None,
        elite_ratio: float = 0.025,
        cxpb: float = 0.975,
        cxpb_low: float = 0.5,
        mutpb: float = 0.2,
        mutpb_low: float = 0.2,
        mutation_weights: list[float] | None = None,
        schedule: dict | None = None,
        n_jobs: int = 1,
        parallel_backend: str = "threading",
        output_reducer=None,
    ):
        self.name = name
        self.pset = pset
        self.n_genes = n_genes
        self.n_genes_max = n_genes_max
        self.pop_size = pop_size
        self.tree_min = tree_min
        self.tree_max = tree_max
        self.height_max = height_max
        self.tree_init_max = tree_init_max if tree_init_max is not None else height_max
        self.combiner_name = combiner
        self.ridge_alphas = ridge_alphas or [1.0, 5.0, 10.0]
        self.regression_degree = regression_degree
        self.fitness = fitness or FitnessEvaluator(metric=mse)
        self.selection = selection or TournamentSelection(size=max(2, int(0.05 * pop_size)))
        self.elite_ratio = elite_ratio
        self.cxpb = cxpb
        self.cxpb_low = cxpb_low
        self.mutpb = mutpb
        self.mutpb_low = mutpb_low
        self.mutation_weights = mutation_weights or [1.0, 1.0, 1.2]
        self.schedule = schedule or {}
        self.n_jobs = n_jobs
        self.parallel_backend = parallel_backend
        self.output_reducer = output_reducer

        self._deap_pset: gp.PrimitiveSet | None = None
        self._toolbox: base.Toolbox | None = None
        self._population: list[Any] = []
        self._hof: tools.HallOfFame | None = None
        self.history: list[dict[str, Any]] = []

    def initialize(self, seed: int | None = None) -> None:
        """Build the DEAP toolbox and create the initial population.

        Must be called before :meth:`evaluate` or any evolution step.

        Parameters
        ----------
        seed : int, optional
            Random seed applied before population generation.
        """
        if seed is not None:
            random.seed(seed)
        self._deap_pset = self.pset.build()
        self._setup_toolbox()
        assert self._toolbox is not None
        self._population = [self._toolbox.individual() for _ in range(self.pop_size)]
        self._hof = tools.HallOfFame(maxsize=10)

    def _setup_toolbox(self) -> None:
        self._toolbox = base.Toolbox()

        def gen_tree():
            return creator.SGGene(
                gp.genHalfAndHalf(self._deap_pset, min_=2, max_=self.tree_init_max)
            )

        def gen_tree_mut():
            # Genes added/replaced during mutation use height_max, not tree_init_max,
            # so evolution can explore deeper structures than the initial population.
            return creator.SGGene(
                gp.genHalfAndHalf(self._deap_pset, min_=2, max_=self.height_max)
            )

        def gen_individual():
            return creator.SGIndividual(gen_tree() for _ in range(self.n_genes))

        self._toolbox.register("gene", gen_tree)
        self._toolbox.register("gene_mut", gen_tree_mut)
        self._toolbox.register("individual", gen_individual)
        self._toolbox.register("mate", gp.cxOnePoint)
        mut_height = max(3, self.height_max // 2)
        self._toolbox.register(
            "expr_mut", gp.genHalfAndHalf,
            pset=self._deap_pset, min_=1, max_=mut_height
        )
        self._toolbox.register(
            "mutate", gp.mutUniform,
            expr=self._toolbox.expr_mut,
            pset=self._deap_pset,
        )
        self._toolbox.register("clone", lambda ind: creator.SGIndividual(
            creator.SGGene(g) for g in ind
        ))

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> None:
        """Evaluate fitness for all individuals and update the Hall of Fame.

        Individuals that raise exceptions during evaluation receive a
        fitness of ``1e9`` (worst possible) and are silently discarded.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input matrix.
        y : np.ndarray of shape (n_samples,)
            Target values.
        """
        combiner_kwargs: dict[str, Any] = {"degree": self.regression_degree}
        if self.combiner_name in ("ridge", "lasso"):
            combiner_kwargs["alphas"] = self.ridge_alphas

        if self.n_jobs == 1:
            for ind in self._population:
                result = self._compute_individual(ind, X, y, combiner_kwargs)
                self._apply_result(ind, result)
        else:
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=self.n_jobs, backend=self.parallel_backend)(
                delayed(self._compute_individual)(ind, X, y, combiner_kwargs)
                for ind in self._population
            )
            for ind, result in zip(self._population, results):
                self._apply_result(ind, result)

        assert self._hof is not None
        self._hof.update(self._population)

    def _compute_individual(
        self, ind: Any, X: np.ndarray, y: np.ndarray, combiner_kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        """Evaluate one individual and return its fitness artifacts.

        Pure with respect to ``ind`` — nothing is mutated here — so the call
        is safe to dispatch to a joblib worker (including process backends,
        where in-place mutations would not propagate back). The returned
        dict is applied to the individual by :meth:`_apply_result`.
        """
        try:
            funcs = [gp.compile(expr=gene, pset=self._deap_pset) for gene in ind]
            G = _build_gene_matrix(funcs, X, self.output_reducer)

            combiner = _get_combiner(self.combiner_name, **combiner_kwargs)
            combiner.fit(G, y)
            y_pred = combiner.predict(G)
            fitness_val = self.fitness.compute(ind, X, y, y_pred)
            return {
                "ok": True,
                "fitness": fitness_val,
                "combiner": combiner,
                "case_errors": np.abs(y - y_pred),
                "gene_outputs_std": G.std(axis=0),
            }
        except Exception as exc:
            return {"ok": False, "error": (type(exc).__name__, str(exc))}

    def _apply_result(self, ind: Any, result: dict[str, Any]) -> None:
        """Write a :meth:`_compute_individual` result back onto ``ind``."""
        if result["ok"]:
            ind._case_errors = result["case_errors"]
            ind.fitness.values = (result["fitness"],)
            ind._combiner = result["combiner"]
            ind._gene_outputs_std = result["gene_outputs_std"]
        else:
            import warnings
            exc_name, exc_msg = result["error"]
            warnings.warn(
                f"Individual evaluation failed ({exc_name}: {exc_msg}); "
                "assigning worst fitness.",
                RuntimeWarning,
                stacklevel=2,
            )
            ind.fitness.values = (1e9,)

    def apply_schedule(self, generation: int) -> None:
        """Apply generation-based hyperparameter updates from :attr:`schedule`.

        Parameters
        ----------
        generation : int
            Current generation index (0-based).
        """
        for param, timeline in self.schedule.items():
            for gen_key in sorted(timeline.keys()):
                if generation >= gen_key:
                    setattr(self, param, timeline[gen_key])

    @property
    def best(self) -> Any:
        """Best individual found so far (Hall of Fame rank-0), or ``None``."""
        return self._hof[0] if self._hof else None

    @property
    def n_elite(self) -> int:
        """Number of elite individuals preserved each generation."""
        return max(1, int(self.elite_ratio * self.pop_size))

    def clone(self) -> "Population":
        """Return a new Population with the same configuration but no trained state.

        Useful for running multiple independent experiments from the same base config.
        Mutable objects (pset, fitness, selection, callbacks) are deep-copied to
        avoid shared state between the clone and the original.

        Returns
        -------
        Population
            Fresh, un-initialized Population with identical hyperparameters.
        """
        import copy
        return Population(
            name=self.name,
            pset=copy.deepcopy(self.pset),
            n_genes=self.n_genes,
            n_genes_max=self.n_genes_max,
            pop_size=self.pop_size,
            tree_min=self.tree_min,
            tree_max=self.tree_max,
            height_max=self.height_max,
            tree_init_max=self.tree_init_max,
            combiner=self.combiner_name,
            ridge_alphas=list(self.ridge_alphas) if self.ridge_alphas else None,
            regression_degree=self.regression_degree,
            fitness=copy.deepcopy(self.fitness),
            selection=copy.deepcopy(self.selection),
            elite_ratio=self.elite_ratio,
            cxpb=self.cxpb,
            cxpb_low=self.cxpb_low,
            mutpb=self.mutpb,
            mutpb_low=self.mutpb_low,
            mutation_weights=list(self.mutation_weights) if self.mutation_weights else None,
            schedule=copy.deepcopy(self.schedule) if self.schedule else None,
            n_jobs=self.n_jobs,
            parallel_backend=self.parallel_backend,
            output_reducer=self.output_reducer,
        )
