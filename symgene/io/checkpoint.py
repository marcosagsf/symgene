import os

try:
    import dill as _pickle
except ImportError:
    import pickle as _pickle


def save_checkpoint(evolver, gen: int) -> str:
    os.makedirs(evolver.checkpoint_dir, exist_ok=True)
    path = os.path.join(evolver.checkpoint_dir, f"gen_{gen:04d}.sgk")
    with open(path, "wb") as f:
        _pickle.dump(evolver, f)
    return path


def load_checkpoint(path: str):
    """Load an evolver checkpoint written by :func:`save_checkpoint`.

    Warning
    -------
    Checkpoints are deserialized with :mod:`pickle`/:mod:`dill`, which can
    execute arbitrary code while unpickling. **Only load ``.sgk`` files you
    created or that come from a trusted source.**
    """
    try:
        import dill as pkl
    except ImportError:
        import pickle as pkl
    with open(path, "rb") as f:
        return pkl.load(f)
