"""Full Spatio-Temporal Graph Neural Network as a LightningModule."""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L

from .encoder import SpatialTemporalEncoder
from .decoder import MLPDecoder

from ...utils.logging import setup_logging

logger = setup_logging(__name__)


class STGNN(L.LightningModule):
    """Spatio-Temporal Graph Neural Network for demand forecasting.

    Architecture:
        1. SpatialTemporalEncoder: STBlocks + temporal pooling
        2. MLPDecoder: readout to single value per node

    Loss: MAE + optional adjacency smoothness regularizer.
    """

    def __init__(
        self,
        node_feat_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        T_in: int = 12,
        T_out: int = 1,
        kernel_size: int = 3,
        dropout: float = 0.1,
        use_attention: bool = True,
        heads: int = 4,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        adj_smoothness_lambda: float = 0.01,
    ):
        """
        Args:
            node_feat_dim: Input feature dimension per node per time step.
            hidden_dim: Hidden dimension.
            num_layers: Number of STBlocks.
            T_in: Input time steps.
            T_out: Output time steps.
            kernel_size: Temporal conv kernel size.
            dropout: Dropout rate.
            use_attention: Use GAT attention.
            heads: GAT heads.
            lr: Learning rate.
            weight_decay: L2 regularization.
            adj_smoothness_lambda: Weight for adjacency smoothness loss.
        """
        super().__init__()
        self.save_hyperparameters()

        self.T_in = T_in
        self.T_out = T_out
        self.lr = lr
        self.weight_decay = weight_decay
        self.adj_smoothness_lambda = adj_smoothness_lambda

        self.encoder = SpatialTemporalEncoder(
            node_feat_dim=node_feat_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            kernel_size=kernel_size,
            dropout=dropout,
            use_attention=use_attention,
            heads=heads,
        )

        self.decoder = MLPDecoder(
            hidden_dim=hidden_dim,
            output_dim=T_out,
            dropout=dropout,
        )

        # Graph structure — set via register_graph() before training
        self.register_buffer("edge_index", torch.empty(2, 0, dtype=torch.long), persistent=True)
        self.register_buffer("edge_weight", torch.empty(0), persistent=True)

        logger.info(
            f"STGNN initialized: "
            f"feat_dim={node_feat_dim}, hidden={hidden_dim}, "
            f"layers={num_layers}, T_in={T_in}, T_out={T_out}"
        )

    def register_graph(self, edge_index: torch.Tensor, edge_weight: torch.Tensor | None = None) -> None:
        """Register the graph structure on the model.

        Must be called before training/inference so the model knows the spatial
        graph.  Both tensors are moved to the model's device automatically.
        """
        self.register_buffer("edge_index", edge_index.clone(), persistent=True)
        if edge_weight is not None:
            self.register_buffer("edge_weight", edge_weight.clone(), persistent=True)
        else:
            self.register_buffer("edge_weight", torch.ones(edge_index.size(1)), persistent=True)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass: predict future demand.

        Args:
            x: Input features (N, T_in, F).
            edge_index: Graph edge indices (2, E). Falls back to registered graph.
            edge_weight: Optional edge weights (E,). Falls back to registered graph.

        Returns:
            Predicted demand (N, T_out).
        """
        if edge_index is None:
            edge_index = self.edge_index
        if edge_weight is None:
            edge_weight = self.edge_weight
        h = self.encoder(x, edge_index, edge_weight)
        y_hat = self.decoder(h)
        return y_hat

    def _adj_smoothness_loss(
        self,
        y_hat: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute adjacency smoothness regularization.

        Encourages connected nodes to have similar predictions:
            L = Σ_{(i,j) ∈ E} w_{ij} * (ŷ_i - ŷ_j)²

        Args:
            y_hat: Predictions (N, 1).
            edge_index: Edge indices (2, E).
            edge_weight: Edge weights (E,).

        Returns:
            Smoothness loss scalar.
        """
        y_i = y_hat[edge_index[0]]  # (E,)
        y_j = y_hat[edge_index[1]]  # (E,)
        diff = (y_i - y_j) ** 2     # (E,)

        if edge_weight is not None:
            diff = diff * edge_weight

        return diff.mean()

    def _shared_step(self, batch: tuple, batch_idx: int, prefix: str) -> torch.Tensor:
        """Common step for train/val/test."""
        x, y = batch

        y_hat = self.forward(x, self.edge_index, self.edge_weight)

        # Main MAE loss
        mae_loss = F.l1_loss(y_hat, y)

        # Adjacency smoothness regularization — only compute if lambda > 0
        if self.adj_smoothness_lambda > 0:
            smooth_loss = self._adj_smoothness_loss(y_hat, self.edge_index, self.edge_weight)
            total_loss = mae_loss + self.adj_smoothness_lambda * smooth_loss
            self.log(f"{prefix}_smoothness", smooth_loss, on_epoch=True)
        else:
            total_loss = mae_loss

        # Logging
        self.log(f"{prefix}_loss", total_loss, prog_bar=True, on_epoch=True)
        self.log(f"{prefix}_mae", mae_loss, prog_bar=True, on_epoch=True)

        return total_loss

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, batch_idx, "train")

    def validation_step(self, batch: tuple, batch_idx: int) -> dict[str, torch.Tensor]:
        loss = self._shared_step(batch, batch_idx, "val")
        return {"val_loss": loss}

    def test_step(self, batch: tuple, batch_idx: int) -> dict[str, torch.Tensor]:
        loss = self._shared_step(batch, batch_idx, "test")
        return {"test_loss": loss}

    def predict_step(
        self,
        batch: tuple,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> torch.Tensor:
        x, _ = batch
        return self.forward(x)

    def configure_optimizers(self) -> dict[str, Any]:
        """Set up AdamW optimizer with ReduceLROnPlateau scheduler.

        ReduceLROnPlateau is preferred over CosineAnnealingWarmRestarts because
        with per-station batching (210 batches/epoch), the cosine restarts would
        fire every 10 updates — far too frequent.  Plateau-based scheduling lets
        the model train until val_loss stops improving, then halves the LR.
        """
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=10,
            min_lr=1e-6,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "frequency": 1,
            },
        }
