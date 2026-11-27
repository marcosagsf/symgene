import numpy as np
import pytest
from symgene.surrogate import SymGeneSurrogate, SurrogateBase, SurrogateResult
from symgene.optimization import PSOOptimizer
from symgene import SymGeneRegressor
from symgene.primitives import STANDARD


def make_regressor():
    return SymGeneRegressor(
        n_genes=3,
        pop_size=20,
        n_gen=10,
        primitives=STANDARD,
        seed=0,
        verbose=0,
    )


def make_pso():
    return PSOOptimizer(n_particles=20, n_iter=30)


def sphere(x):
    return float(np.sum(x ** 2))


def forrester(x):
    xv = float(x[0])
    return float((6 * xv - 2) ** 2 * np.sin(12 * xv - 4))


# ------------------------------------------------------------------
# Backward-compat: SurrogateResult still importable from mggp_surrogate
# ------------------------------------------------------------------

def test_surrogate_result_fields():
    from symgene.surrogate.mggp_surrogate import SurrogateResult as SR
    r = SR(
        x_best=np.array([1.0]),
        f_best=0.5,
        f_true=0.6,
        optim_result=None,
        surrogate=None,
    )
    assert r.f_best == 0.5
    assert r.f_true == 0.6


def test_surrogate_fit_stores_data():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (30, 1))
    y = np.array([forrester(X[i]) for i in range(30)])
    s = SymGeneSurrogate(make_regressor(), make_pso(), seed=0)
    s.fit(X, y)
    assert s.X_train_ is not None
    assert s.surrogate_ is not None


def test_surrogate_predict_after_fit():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (30, 1))
    y = np.array([forrester(X[i]) for i in range(30)])
    s = SymGeneSurrogate(make_regressor(), make_pso(), seed=0)
    s.fit(X, y)
    preds = s.predict(X)
    assert preds.shape == (30,)


def test_surrogate_predict_before_fit_raises():
    s = SymGeneSurrogate(make_regressor(), make_pso())
    with pytest.raises(RuntimeError):
        s.predict(np.array([[0.5]]))


def test_surrogate_optimize_returns_result():
    from symgene.surrogate.mggp_surrogate import SurrogateResult as SR
    s = SymGeneSurrogate(make_regressor(), make_pso(), n_samples=30, seed=0)
    result = s.optimize(forrester, bounds=[(0.0, 1.0)])
    assert isinstance(result, SR)
    assert result.x_best.shape == (1,)
    assert isinstance(result.f_true, float)


def test_surrogate_optimize_bounds_respected():
    s = SymGeneSurrogate(make_regressor(), make_pso(), n_samples=20, seed=0)
    result = s.optimize(sphere, bounds=[(1.0, 2.0), (1.0, 2.0)])
    assert np.all(result.x_best >= 1.0)
    assert np.all(result.x_best <= 2.0)


def test_surrogate_lhs_coverage():
    from symgene.surrogate.mggp_surrogate import SymGeneSurrogate as SS
    rng = np.random.default_rng(0)
    lo = np.array([0.0, 0.0])
    hi = np.array([1.0, 1.0])
    X = SS._lhs(rng, lo, hi, n=20)
    assert X.shape == (20, 2)
    assert np.all(X >= 0.0) and np.all(X <= 1.0)


def test_surrogate_maximize():
    from symgene.surrogate.mggp_surrogate import SurrogateResult as SR
    # Negate sphere: maximum at (0,0)
    neg_sphere = lambda x: -float(np.sum(x ** 2))
    s = SymGeneSurrogate(make_regressor(), make_pso(), n_samples=20, maximize=True, seed=0)
    result = s.optimize(neg_sphere, bounds=[(-3.0, 3.0), (-3.0, 3.0)])
    assert isinstance(result, SR)


# ------------------------------------------------------------------
# Task 7: New tests for SurrogateBase, MLPSurrogate, Torch, Keras
# ------------------------------------------------------------------

def test_surrogate_base_is_abstract():
    """SurrogateBase cannot be instantiated directly."""
    with pytest.raises(TypeError):
        SurrogateBase(optimizer=make_pso())


def test_symgene_surrogate_inherits_base():
    s = SymGeneSurrogate(make_regressor(), make_pso())
    assert isinstance(s, SurrogateBase)


def test_mlp_surrogate_fit_predict():
    """MLPSurrogate.fit() + predict() on simple sine data."""
    from symgene.surrogate.mlp_surrogate import MLPSurrogate
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 2 * np.pi, (50, 1))
    y = np.sin(X.ravel())
    mlp = MLPSurrogate(optimizer=make_pso(), hidden_layer_sizes=(32, 32),
                       max_iter=200, seed=42)
    mlp.fit(X, y)
    preds = mlp.predict(X)
    assert preds.shape == (50,)
    # Should have reasonable correlation with sine
    assert np.corrcoef(preds, y)[0, 1] > 0.5


def test_mlp_surrogate_predict_before_fit_raises():
    from symgene.surrogate.mlp_surrogate import MLPSurrogate
    mlp = MLPSurrogate(optimizer=make_pso())
    with pytest.raises(RuntimeError):
        mlp.predict(np.array([[1.0]]))


def test_mlp_surrogate_inherits_base():
    from symgene.surrogate.mlp_surrogate import MLPSurrogate
    mlp = MLPSurrogate(optimizer=make_pso())
    assert isinstance(mlp, SurrogateBase)


def test_mlp_surrogate_optimize_returns_surrogate_result():
    from symgene.surrogate.mlp_surrogate import MLPSurrogate
    mlp = MLPSurrogate(optimizer=make_pso(), n_samples=20, seed=0)
    result = mlp.optimize(sphere, bounds=[(-2.0, 2.0), (-2.0, 2.0)])
    assert isinstance(result, SurrogateResult)
    assert result.x_best.shape == (2,)
    assert isinstance(result.f_true, float)


def test_torch_surrogate():
    torch = pytest.importorskip("torch")
    from symgene.surrogate.torch_surrogate import TorchSurrogate

    model = torch.nn.Sequential(
        torch.nn.Linear(1, 16),
        torch.nn.ReLU(),
        torch.nn.Linear(16, 1),
    )
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (30, 1)).astype(np.float32)
    y = np.sin(X.ravel() * np.pi)

    ts = TorchSurrogate(model=model, optimizer=make_pso(), n_samples=30, seed=0)
    ts.fit(X, y)
    preds = ts.predict(X)
    assert preds.shape == (30,)
    assert isinstance(ts, SurrogateBase)


def test_torch_surrogate_optimize():
    torch = pytest.importorskip("torch")
    from symgene.surrogate.torch_surrogate import TorchSurrogate

    model = torch.nn.Sequential(
        torch.nn.Linear(2, 16),
        torch.nn.ReLU(),
        torch.nn.Linear(16, 1),
    )
    ts = TorchSurrogate(model=model, optimizer=make_pso(), n_samples=20, seed=0)
    result = ts.optimize(sphere, bounds=[(-2.0, 2.0), (-2.0, 2.0)])
    assert isinstance(result, SurrogateResult)
    assert result.x_best.shape == (2,)


def test_keras_surrogate():
    tf = pytest.importorskip("tensorflow")
    from symgene.surrogate.keras_surrogate import KerasSurrogate

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(16, activation='relu', input_shape=(1,)),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer='adam', loss='mse')

    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (30, 1)).astype(np.float32)
    y = np.sin(X.ravel() * np.pi)

    ks = KerasSurrogate(model=model, optimizer=make_pso(), n_samples=30, seed=0)
    ks.fit(X, y)
    preds = ks.predict(X)
    assert preds.shape == (30,)
    assert isinstance(ks, SurrogateBase)


def test_keras_surrogate_optimize():
    tf = pytest.importorskip("tensorflow")
    from symgene.surrogate.keras_surrogate import KerasSurrogate

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(16, activation='relu', input_shape=(2,)),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer='adam', loss='mse')

    ks = KerasSurrogate(model=model, optimizer=make_pso(), n_samples=20, seed=0)
    result = ks.optimize(sphere, bounds=[(-2.0, 2.0), (-2.0, 2.0)])
    assert isinstance(result, SurrogateResult)
    assert result.x_best.shape == (2,)
