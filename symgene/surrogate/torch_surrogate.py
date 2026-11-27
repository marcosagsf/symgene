"""TorchSurrogate — any PyTorch nn.Module as surrogate backend."""
from __future__ import annotations
import numpy as np
from symgene.surrogate.base import SurrogateBase


class TorchSurrogate(SurrogateBase):
    """Surrogate wrapping a pre-trained PyTorch model.

    The user trains the model externally and passes it here.
    Requires torch (pip install torch).

    Parameters
    ----------
    model : torch.nn.Module
        Pre-trained model. Must accept (N, n_features) float tensor.
    optimizer : Optimizer
    n_samples : int, default 50
    maximize : bool, default False
    seed : int or None
    """

    def __init__(self, model, optimizer, n_samples=50, maximize=False, seed=None):
        super().__init__(optimizer=optimizer, n_samples=n_samples,
                         maximize=maximize, seed=seed)
        self.model = model

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchSurrogate":
        try:
            import torch
        except ImportError:
            raise ImportError("torch is required: pip install torch")
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        # Fine-tune for a few epochs if the model has parameters
        if list(self.model.parameters()):
            opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
            self.model.train()
            for _ in range(50):
                opt.zero_grad()
                pred = self.model(X_t)
                loss = torch.nn.functional.mse_loss(pred, y_t)
                loss.backward()
                opt.step()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        try:
            import torch
        except ImportError:
            raise ImportError("torch is required: pip install torch")
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            out = self.model(X_t)
        return out.numpy().ravel()
