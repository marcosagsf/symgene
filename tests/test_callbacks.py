import pytest
from symgene.callbacks import Callback, GenerationLogger


def test_callback_base_noop():
    cb = Callback()
    cb.on_train_begin()
    assert cb.on_generation_end(0, {}) is None
    cb.on_train_end()


def test_generation_logger_every(capsys):
    cb = GenerationLogger(every=5)
    cb.on_train_begin()
    for gen in range(10):
        logs = {"gen": gen, "pop1_train_mse": 0.5 - gen * 0.05}
        cb.on_generation_end(gen, logs)
    captured = capsys.readouterr()
    lines = [l for l in captured.out.splitlines() if l]
    assert len(lines) == 2  # gen 0 and gen 5


def test_generation_logger_metrics_filter(capsys):
    cb = GenerationLogger(metrics=["pop1_train_mse"])
    cb.on_train_begin()
    logs = {"gen": 0, "pop1_train_mse": 0.5, "pop1_val_r2": 0.9}
    cb.on_generation_end(0, logs)
    captured = capsys.readouterr()
    assert "train_mse" in captured.out
    assert "val_r2" not in captured.out


def test_generation_logger_file(tmp_path):
    log_path = str(tmp_path / "run.log")
    cb = GenerationLogger(every=1, file=log_path)
    cb.on_train_begin()
    cb.on_generation_end(0, {"gen": 0, "pop1_train_mse": 0.5})
    cb.on_train_end()
    with open(log_path) as f:
        content = f.read()
    assert "gen=0" in content
    assert "train_mse" in content


def test_evolver_calls_on_train_begin_and_end():
    class TrackingCallback(Callback):
        def __init__(self):
            self.begin_count = 0
            self.end_count = 0
        def on_train_begin(self, logs=None):
            self.begin_count += 1
        def on_train_end(self, logs=None):
            self.end_count += 1

    import numpy as np
    from symgene import PrimitiveSet, Population, SymGeneEvolver
    from symgene.primitives import STANDARD
    pset = PrimitiveSet(n_inputs=2)
    pset.add_from_catalog(STANDARD)
    pop = Population("p", pset, n_genes=2, pop_size=10, n_genes_max=4)
    cb = TrackingCallback()
    evolver = SymGeneEvolver(populations=[pop], n_gen=2, callbacks=[cb], verbose=0)
    X = np.random.rand(20, 2)
    y = np.random.rand(20)
    evolver.fit(X, {"p": y})
    assert cb.begin_count == 1
    assert cb.end_count == 1


def test_evolver_logs_contain_population_metrics():
    class LogCapture(Callback):
        def __init__(self):
            self.last_logs = None
        def on_generation_end(self, gen, logs=None):
            self.last_logs = logs

    import numpy as np
    from symgene import PrimitiveSet, Population, SymGeneEvolver
    from symgene.primitives import STANDARD
    pset = PrimitiveSet(n_inputs=2)
    pset.add_from_catalog(STANDARD)
    pop = Population("myp", pset, n_genes=2, pop_size=10, n_genes_max=4)
    cb = LogCapture()
    evolver = SymGeneEvolver(populations=[pop], n_gen=2, callbacks=[cb], verbose=0)
    X = np.random.rand(20, 2)
    y = np.random.rand(20)
    evolver.fit(X, {"myp": y})
    assert cb.last_logs is not None
    assert "gen" in cb.last_logs
    assert "myp_train_mse" in cb.last_logs


def test_evolver_stops_on_early_stopping_signal():
    """When a callback returns True from on_generation_end, evolution stops early."""
    class StopAtGen2(Callback):
        def on_generation_end(self, gen, logs=None):
            return True if gen >= 2 else None

    import numpy as np
    from symgene import PrimitiveSet, Population, SymGeneEvolver
    from symgene.primitives import STANDARD
    pset = PrimitiveSet(n_inputs=2)
    pset.add_from_catalog(STANDARD)
    pop = Population("p", pset, n_genes=2, pop_size=10, n_genes_max=4)
    cb = StopAtGen2()
    evolver = SymGeneEvolver(populations=[pop], n_gen=20, callbacks=[cb], verbose=0)
    X = np.random.rand(20, 2)
    y = np.random.rand(20)
    results = evolver.fit(X, {"p": y})
    # If early stopping worked, history should have at most 3 entries (gen 0,1,2)
    history = results["p"].history_
    assert len(history) <= 3


from symgene.callbacks.early_stopping import EarlyStopping


def test_early_stopping_triggers():
    cb = EarlyStopping(monitor="pop1_train_mse", patience=3, min_delta=1e-4)
    cb.on_train_begin()
    log_values = [0.5, 0.499, 0.498, 0.497, 0.497, 0.497, 0.497]
    results = [cb.on_generation_end(i, {"gen": i, "pop1_train_mse": v}) for i, v in enumerate(log_values)]
    assert True in results


def test_early_stopping_no_trigger_with_improvement():
    cb = EarlyStopping(monitor="pop1_train_mse", patience=5, min_delta=1e-4)
    cb.on_train_begin()
    result = None
    for i in range(10):
        result = cb.on_generation_end(i, {"gen": i, "pop1_train_mse": 1.0 / (i + 1)})
    assert result is None


def test_early_stopping_maximize_mode():
    cb = EarlyStopping(monitor="pop1_val_r2", patience=2, min_delta=1e-4, mode="max")
    cb.on_train_begin()
    results = [cb.on_generation_end(i, {"gen": i, "pop1_val_r2": 0.8}) for i in range(5)]
    assert True in results


def test_early_stopping_missing_monitor_ignored():
    cb = EarlyStopping(monitor="does_not_exist", patience=2)
    cb.on_train_begin()
    result = None
    for i in range(5):
        result = cb.on_generation_end(i, {"gen": i, "pop1_train_mse": 0.5})
    assert result is None


def test_early_stopping_resets_on_train_begin():
    cb = EarlyStopping(monitor="pop1_train_mse", patience=2)
    cb.on_train_begin()
    for i in range(5):
        cb.on_generation_end(i, {"gen": i, "pop1_train_mse": 0.5})
    cb.on_train_begin()
    result = cb.on_generation_end(0, {"gen": 0, "pop1_train_mse": 0.9})
    assert result is None


def test_early_stopping_fires_before_n_gen_with_evolver():
    """EarlyStopping with large min_delta must stop the evolver before n_gen."""
    import numpy as np
    from symgene import PrimitiveSet, Population, SymGeneEvolver
    from symgene.primitives import STANDARD

    n_gen = 20
    pset = PrimitiveSet(n_inputs=2)
    pset.add_from_catalog(STANDARD)
    pop = Population("p1", pset, n_genes=2, pop_size=10, n_genes_max=4)

    cb = EarlyStopping(
        monitor="p1_train_mse",
        patience=1,
        min_delta=1e9,  # artificially huge → never "improves" → fires at gen 1
        mode="min",
    )

    X2 = np.random.default_rng(7).standard_normal((30, 2))
    y2 = X2[:, 0] ** 2
    evolver = SymGeneEvolver(populations=[pop], n_gen=n_gen, callbacks=[cb], verbose=0)
    results = evolver.fit(X2, {"p1": y2})

    assert len(results["p1"].history_) < n_gen

def test_generation_logger_del_closes_file(tmp_path):
    cb = GenerationLogger(file=str(tmp_path / "del_test.log"))
    cb.on_train_begin()
    assert cb._fh is not None
    cb.__del__()
    assert cb._fh is None


def test_generation_logger_del_exception_is_swallowed():
    from unittest.mock import MagicMock
    cb = GenerationLogger()
    cb._fh = MagicMock()
    cb._fh.close.side_effect = OSError("simulated close error")
    cb.__del__()
    assert cb._fh is None
