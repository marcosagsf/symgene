"""
Optimization benchmark functions with known global optima.
Used to validate surrogate-assisted optimization workflows.
"""
from typing import NamedTuple, Callable
import numpy as np


class OptimBenchmark(NamedTuple):
    fn: Callable[[np.ndarray], float]   # objective (to minimize)
    bounds: list[tuple[float, float]]   # search domain per dimension
    x_opt: np.ndarray                   # known global optimum location
    f_opt: float                        # known global optimum value
    name: str
    formula: str                        # human-readable formula string
    n_inputs: int


def forrester_1d(noise: float = 0.0, seed: int = 0) -> OptimBenchmark:
    """Forrester et al. (2008) 1D benchmark.

    ::

        f(x) = (6x - 2)^2 * sin(12x - 4),  x in [0, 1]

    Global minimum at x ~ 0.7572, f ~ -6.0207. A classic surrogate-modeling
    benchmark.
    """
    rng = np.random.default_rng(seed)

    def fn(x: np.ndarray) -> float:
        xv = float(x[0])
        val = (6 * xv - 2) ** 2 * np.sin(12 * xv - 4)
        if noise > 0:
            val += rng.normal(0, noise)
        return float(val)

    return OptimBenchmark(
        fn=fn,
        bounds=[(0.0, 1.0)],
        x_opt=np.array([0.7572]),
        f_opt=-6.0207,
        name="Forrester1D",
        formula="(6x - 2)^2 * sin(12x - 4)",
        n_inputs=1,
    )


def himmelblau_2d() -> OptimBenchmark:
    """Himmelblau's function.

    ::

        f(x, y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2,  x, y in [-5, 5]

    Four global minima, all at f = 0: (3, 2), (-2.805, 3.131),
    (-3.779, -3.283), and (3.584, -1.848).
    """
    def fn(x: np.ndarray) -> float:
        return float((x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2)

    return OptimBenchmark(
        fn=fn,
        bounds=[(-5.0, 5.0), (-5.0, 5.0)],
        x_opt=np.array([3.0, 2.0]),
        f_opt=0.0,
        name="Himmelblau2D",
        formula="(x^2 + y - 11)^2 + (x + y^2 - 7)^2",
        n_inputs=2,
    )


def schwefel_2d() -> OptimBenchmark:
    """Schwefel function (2D).

    ::

        f(x, y) = 418.9829*2 - x*sin(sqrt(|x|)) - y*sin(sqrt(|y|))

    Global minimum at (420.9687, 420.9687), f ~ 0. Highly multimodal, with
    many deceptive local minima far from the global optimum.
    Domain: x, y in [-500, 500].
    """
    def fn(x: np.ndarray) -> float:
        return float(418.9829 * 2 - x[0] * np.sin(np.sqrt(abs(x[0])))
                     - x[1] * np.sin(np.sqrt(abs(x[1]))))

    return OptimBenchmark(
        fn=fn,
        bounds=[(-500.0, 500.0), (-500.0, 500.0)],
        x_opt=np.array([420.9687, 420.9687]),
        f_opt=0.0,
        name="Schwefel2D",
        formula="418.9829*2 - x*sin(sqrt(|x|)) - y*sin(sqrt(|y|))",
        n_inputs=2,
    )


def rastrigin_2d() -> OptimBenchmark:
    """Rastrigin function (2D).

    f(x1, x2) = 20 + x1^2 - 10*cos(2*pi*x1) + x2^2 - 10*cos(2*pi*x2)
    Domain: [-5.12, 5.12]^2. Global minimum at (0, 0), f = 0.
    ~50 local minima uniformly distributed.
    """
    def fn(x: np.ndarray) -> float:
        return float(20 + x[0]**2 - 10*np.cos(2*np.pi*x[0])
                     + x[1]**2 - 10*np.cos(2*np.pi*x[1]))

    return OptimBenchmark(
        fn=fn,
        bounds=[(-5.12, 5.12), (-5.12, 5.12)],
        x_opt=np.array([0.0, 0.0]),
        f_opt=0.0,
        name="Rastrigin2D",
        formula="20 + x1^2 - 10*cos(2pi*x1) + x2^2 - 10*cos(2pi*x2)",
        n_inputs=2,
    )


def rosenbrock_2d() -> OptimBenchmark:
    """Rosenbrock function (2D).

    f(x1, x2) = 100*(x2 - x1^2)^2 + (1 - x1)^2
    Domain: [-2, 2]^2. Global minimum at (1, 1), f = 0.
    Narrow curved valley, classic convergence test.
    """
    def fn(x: np.ndarray) -> float:
        return float(100*(x[1] - x[0]**2)**2 + (1 - x[0])**2)

    return OptimBenchmark(
        fn=fn,
        bounds=[(-2.0, 2.0), (-2.0, 2.0)],
        x_opt=np.array([1.0, 1.0]),
        f_opt=0.0,
        name="Rosenbrock2D",
        formula="100*(x2 - x1^2)^2 + (1 - x1)^2",
        n_inputs=2,
    )


def branin_2d() -> OptimBenchmark:
    """Branin function (2D).

    3 global minima with f ≈ 0.397887.
    Domain: x1 in [-5, 10], x2 in [0, 15].
    """
    a, b, c, r, s, t = 1, 5.1/(4*np.pi**2), 5/np.pi, 6, 10, 1/(8*np.pi)

    def fn(x: np.ndarray) -> float:
        return float(
            a*(x[1] - b*x[0]**2 + c*x[0] - r)**2
            + s*(1 - t)*np.cos(x[0]) + s
        )

    return OptimBenchmark(
        fn=fn,
        bounds=[(-5.0, 10.0), (0.0, 15.0)],
        x_opt=np.array([-np.pi, 12.275]),
        f_opt=0.397887,
        name="Branin2D",
        formula="a*(x2 - b*x1^2 + c*x1 - r)^2 + s*(1-t)*cos(x1) + s",
        n_inputs=2,
    )


def goldstein_price_2d() -> OptimBenchmark:
    """Goldstein-Price function (2D).

    Degree-4 polynomial. Global minimum at (0, -1), f = 3.
    Domain: [-2, 2]^2.
    """
    def fn(x: np.ndarray) -> float:
        x1, x2 = float(x[0]), float(x[1])
        a = 1 + (x1 + x2 + 1)**2 * (19 - 14*x1 + 3*x1**2 - 14*x2 + 6*x1*x2 + 3*x2**2)
        b = 30 + (2*x1 - 3*x2)**2 * (18 - 32*x1 + 12*x1**2 + 48*x2 - 36*x1*x2 + 27*x2**2)
        return float(a * b)

    return OptimBenchmark(
        fn=fn,
        bounds=[(-2.0, 2.0), (-2.0, 2.0)],
        x_opt=np.array([0.0, -1.0]),
        f_opt=3.0,
        name="GoldsteinPrice2D",
        formula="(1+(x1+x2+1)^2*(19-14x1+3x1^2-14x2+6x1x2+3x2^2))*(30+(2x1-3x2)^2*(...))",
        n_inputs=2,
    )


def ackley_2d() -> OptimBenchmark:
    """Ackley function (2D).

    Global minimum at (0, 0), f = 0, over x, y in [-5, 5]. Many local minima,
    which makes it challenging for gradient-free optimizers.
    """
    def fn(x: np.ndarray) -> float:
        a, b, c = 20.0, 0.2, 2 * np.pi
        d = len(x)
        sum_sq = np.sum(x ** 2)
        sum_cos = np.sum(np.cos(c * x))
        return float(
            -a * np.exp(-b * np.sqrt(sum_sq / d))
            - np.exp(sum_cos / d)
            + a + np.e
        )

    return OptimBenchmark(
        fn=fn,
        bounds=[(-5.0, 5.0), (-5.0, 5.0)],
        x_opt=np.array([0.0, 0.0]),
        f_opt=0.0,
        name="Ackley2D",
        formula="-20*exp(-0.2*sqrt(0.5*(x^2+y^2))) - exp(0.5*(cos(2pi*x)+cos(2pi*y))) + 20 + e",
        n_inputs=2,
    )
