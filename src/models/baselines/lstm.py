"""LSTM baseline: simple LSTM without spatial graph structure.

Pools all stations' time series, uses the same temporal features as ST-GNN,
but has no graph convolution / attention. This isolates the value of
spatial structure in the ST-GNN.
"""

from typing import Optional
import numpy as np
import torch
import torch.nn as nn

from .base import BaseBaseline
from ...utils.logging import setup_logging

logger = setup_logging(__name__)


class LSTMBaseline(BaseBaseline):
    """Simple LSTM regressor without spatial information.

    Architecture:
        Linear(in_features → hidden_dim)
        → LSTM(hidden_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        → Linear(hidden_dim → T_out)

    Trains on pooled station data (all stations together) using MSE loss
    and early stopping on validation loss.

    This model is the closest non-graph counterpart to ST-GNN —
    the main difference is the absence of graph convolution.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 1,
        lr: float = 1e-3,
        max_epochs: int = 50,
        batch_size: int = 64,
        patience: int = 5,
    ):
        super().__init__(name=f"LSTM(h={hidden_dim})")
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lr = lr
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.patience = patience
        self._model: Optional[nn.Module] = None

    class _LSTMNet(nn.Module):
        def __init__(self, in_features: int, hidden_dim: int, num_layers: int, T_out: int):
            super().__init__()
            self.input_proj = nn.Linear(in_features, hidden_dim)
            self.lstm = nn.LSTM(
                hidden_dim, hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=0.0 if num_layers == 1 else 0.1,
            )
            self.output = nn.Linear(hidden_dim, T_out)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (N, T_in, F)
            h = self.input_proj(x)  # (N, T_in, hidden)
            lstm_out, _ = self.lstm(h)  # (N, T_in, hidden)
            # Take last time step output
            last_h = lstm_out[:, -1, :]  # (N, hidden)
            return self.output(last_h)  # (N, T_out)

    def _to_dataloader(self, graph: dict, shuffle: bool) -> Optional[torch.utils.data.DataLoader]:
        if graph.get("x") is None or len(graph["x"]) == 0:
            return None
        x = graph["x"] if isinstance(graph["x"], torch.Tensor) else torch.tensor(graph["x"], dtype=torch.float32)
        y = graph["y"] if isinstance(graph["y"], torch.Tensor) else torch.tensor(graph["y"], dtype=torch.float32)
        dataset = torch.utils.data.TensorDataset(x, y)
        return torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=shuffle,
        )

    def fit(
        self,
        train_graph: dict,
        val_graph: Optional[dict] = None,
    ) -> "LSTMBaseline":
        """Train LSTM with early stopping."""
        in_features = train_graph["x"].shape[-1]
        T_out = train_graph.get("T_out", 1)

        self._model = self._LSTMNet(
            in_features=in_features,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            T_out=T_out,
        )

        # Move to GPU if available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(device)
        self._device = device
        logger.info(f"LSTM device: {device}")

        train_loader = self._to_dataloader(train_graph, shuffle=True)
        val_loader = self._to_dataloader(val_graph, shuffle=False) if val_graph else None

        if train_loader is None:
            raise ValueError("Training data is empty")

        optimizer = torch.optim.AdamW(self._model.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3,
        )
        loss_fn = nn.L1Loss()  # MAE

        best_val_loss = float("inf")
        best_state = None
        epochs_no_improve = 0

        n_train = len(train_loader.dataset)
        logger.info(f"LSTM training: {n_train} samples, features={in_features}, T_out={T_out}")

        for epoch in range(self.max_epochs):
            self._model.train()
            train_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                pred = self._model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(xb)

            train_loss /= n_train

            # Validation
            val_loss = train_loss
            if val_loader:
                self._model.eval()
                val_loss = 0.0
                n_val = len(val_loader.dataset)
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb, yb = xb.to(device), yb.to(device)
                        pred = self._model(xb)
                        val_loss += loss_fn(pred, yb).item() * len(xb)
                val_loss /= n_val
                scheduler.step(val_loss)

            if (epoch + 1) % 10 == 0 or epoch == 0:
                logger.info(f"  Epoch {epoch+1:3d}/{self.max_epochs}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in self._model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    logger.info(f"  Early stopping at epoch {epoch+1}")
                    break

        # Restore best model
        if best_state is not None:
            self._model.load_state_dict(best_state)

        logger.info(f"LSTM training complete: best_val_loss={best_val_loss:.4f}")
        return self

    def predict(self, graph: dict) -> np.ndarray:
        """Generate LSTM predictions."""
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        loader = self._to_dataloader(graph, shuffle=False)
        if loader is None:
            return np.array([]).reshape(-1, 1)

        self._model.eval()
        all_preds = []
        with torch.no_grad():
            for xb, _ in loader:
                xb = xb.to(self._device)
                pred = self._model(xb)
                all_preds.append(pred.cpu().numpy())

        return np.concatenate(all_preds, axis=0)
