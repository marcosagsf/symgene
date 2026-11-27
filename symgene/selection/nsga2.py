"""NSGA-II multi-objective selection for accuracy vs. complexity trade-off."""
from __future__ import annotations
import numpy as np


class NSGA2Selection:
    """NSGA-II selection operating on (fitness, complexity) objectives.

    Minimizes both error (objective 1) and tree complexity (objective 2).
    Complexity is computed as total number of nodes across all gene trees.

    Parameters
    ----------
    complexity_weight : float, default 1.0
        Relative weight for complexity in crowding distance. Has no effect
        on Pareto dominance — just affects tie-breaking in crowding distance.

    Examples
    --------
    >>> sel = NSGA2Selection()
    >>> selected = sel.select(population, k=50)
    """

    def __init__(self, complexity_weight: float = 1.0):
        self.complexity_weight = complexity_weight

    def select(self, population: list, k: int,
               fitness_attr: str = "fitness", minimize: bool = True) -> list:
        """Select k individuals using NSGA-II ranking + crowding distance.

        Parameters
        ----------
        population : list
            List of DEAP individuals. Each must have .fitness.values[0] (error)
            and be iterable to compute len(gene) per gene.
        k : int
            Number of individuals to select.
        fitness_attr : str
            Attribute name for fitness. Default "fitness".
        minimize : bool
            If True, lower fitness is better.

        Returns
        -------
        list
            k selected individuals.
        """
        if not population:
            return []
        k = min(k, len(population))

        errors = np.array([
            self._get_fitness(ind, fitness_attr) for ind in population
        ], dtype=float)
        complexities = np.array([
            sum(len(gene) for gene in ind) for ind in population
        ], dtype=float)

        if not minimize:
            errors = -errors

        ranks, crowding = self._fast_nondominated_sort_and_crowding(
            errors, complexities
        )
        order = np.lexsort((-crowding, ranks))
        return [population[i] for i in order[:k]]

    @staticmethod
    def _get_fitness(ind, fitness_attr: str) -> float:
        f = getattr(ind, fitness_attr, None)
        if f is None:
            return float("inf")
        if hasattr(f, "values"):
            return float(f.values[0]) if f.values else float("inf")
        return float(f)

    @staticmethod
    def _fast_nondominated_sort_and_crowding(
        errors: np.ndarray, complexities: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Pareto ranks and crowding distances.

        Returns
        -------
        ranks : np.ndarray of int
            Pareto front rank for each individual (1 = non-dominated).
        crowding : np.ndarray of float
            Crowding distance (inf for edge solutions).
        """
        n = len(errors)
        ranks = np.zeros(n, dtype=int)
        domination_count = np.zeros(n, dtype=int)
        dominated_by: list[list[int]] = [[] for _ in range(n)]

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                # j dominates i if j is at least as good on both, better on one
                if (errors[j] <= errors[i] and complexities[j] <= complexities[i] and
                        (errors[j] < errors[i] or complexities[j] < complexities[i])):
                    domination_count[i] += 1
                    dominated_by[j].append(i)

        current_front = [i for i in range(n) if domination_count[i] == 0]
        front_rank = 1
        while current_front:
            for i in current_front:
                ranks[i] = front_rank
            next_front = []
            for i in current_front:
                for j in dominated_by[i]:
                    domination_count[j] -= 1
                    if domination_count[j] == 0:
                        next_front.append(j)
            current_front = next_front
            front_rank += 1

        # Crowding distance per front
        crowding = np.zeros(n, dtype=float)
        max_rank = int(ranks.max()) if n > 0 else 0
        for r in range(1, max_rank + 1):
            front_idx = np.where(ranks == r)[0]
            if len(front_idx) == 0:
                continue
            crowding = _crowding_distance_front(
                front_idx, errors, complexities, crowding
            )

        return ranks, crowding


def _crowding_distance_front(
    front_idx: np.ndarray,
    errors: np.ndarray,
    complexities: np.ndarray,
    crowding: np.ndarray,
) -> np.ndarray:
    """Compute crowding distance for individuals in a front."""
    m = len(front_idx)
    if m <= 2:
        crowding[front_idx] = float("inf")
        return crowding

    for obj_vals in (errors[front_idx], complexities[front_idx]):
        order = np.argsort(obj_vals)
        sorted_idx = front_idx[order]
        crowding[sorted_idx[0]] = float("inf")
        crowding[sorted_idx[-1]] = float("inf")
        obj_range = obj_vals[order[-1]] - obj_vals[order[0]]
        if obj_range == 0:
            continue
        for k in range(1, m - 1):
            crowding[sorted_idx[k]] += (
                obj_vals[order[k + 1]] - obj_vals[order[k - 1]]
            ) / obj_range

    return crowding
