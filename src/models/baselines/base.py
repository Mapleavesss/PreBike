"""Abstract base class for all baseline models."""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


class BaseBaseline(ABC):
    """All baseline models share this interface."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def fit(
        self,
        train_graph: dict,
        val_graph: Optional[dict] = None,
    ) -> "BaseBaseline":
        """Train the model on graph data.

        Args:
            train_graph: Graph dict from PyGGraphBuilder with keys
                'x' (N, T_in, F), 'y' (N, 1), 'station_ids', 'timestamps'.
            val_graph: Optional validation graph dict (same format).
                Some baselines (LSTM) use this for early stopping.

        Returns:
            self.
        """
        ...

    @abstractmethod
    def predict(self, graph: dict) -> np.ndarray:
        """Generate predictions.

        Args:
            graph: Graph dict with key 'x' (N, T_in, F).

        Returns:
            np.ndarray of shape (N, 1) — predicted demand values.
        """
        ...

    @staticmethod
    def _flatten_features(graph: dict) -> np.ndarray:
        """Flatten (N, T_in, F) → (N, T_in*F) for tabular models.

        Takes the last T_in step only (most recent observation) as a simpler
        alternative — use `_last_step_features()` for that.
        """
        x = graph["x"].numpy() if hasattr(graph["x"], "numpy") else np.asarray(graph["x"])
        return x.reshape(x.shape[0], -1)

    @staticmethod
    def _last_step_features(graph: dict) -> np.ndarray:
        """Extract only the last (most recent) time step: (N, T_in, F) → (N, F)."""
        x = graph["x"].numpy() if hasattr(graph["x"], "numpy") else np.asarray(graph["x"])
        return x[:, -1, :]

    @staticmethod
    def _targets(graph: dict) -> np.ndarray:
        """Extract targets as (N,) 1D array."""
        y = graph["y"].numpy() if hasattr(graph["y"], "numpy") else np.asarray(graph["y"])
        return y.ravel()
