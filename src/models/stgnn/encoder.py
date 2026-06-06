"""Spatio-temporal encoder: stacked STBlocks."""

import torch
import torch.nn as nn

from .layers import STBlock


class SpatialTemporalEncoder(nn.Module):
    """Encoder composed of a stack of spatio-temporal blocks.

    Projects input features to hidden_dim, processes through L STBlocks,
    and aggregates the temporal dimension via global average pooling.
    """

    def __init__(
        self,
        node_feat_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.1,
        use_attention: bool = True,
        heads: int = 4,
    ):
        """
        Args:
            node_feat_dim: Input feature dimension per node per time step.
            hidden_dim: Hidden dimension throughout the encoder.
            num_layers: Number of stacked STBlocks.
            kernel_size: Temporal convolution kernel size.
            dropout: Dropout rate.
            use_attention: Use GAT attention in spatial convolutions.
            heads: Number of attention heads (GAT).
        """
        super().__init__()

        # Input projection: node_feat_dim -> hidden_dim
        self.input_proj = nn.Linear(node_feat_dim, hidden_dim)

        # Stack of STBlocks
        self.blocks = nn.ModuleList([
            STBlock(
                hidden_dim=hidden_dim,
                kernel_size=kernel_size,
                dropout=dropout,
                use_attention=use_attention,
                heads=heads,
            )
            for _ in range(num_layers)
        ])

        # Temporal pooling: aggregate T steps into a single vector
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode spatio-temporal features.

        Args:
            x: Input node features (N, T_in, F).
            edge_index: Graph edge indices (2, E).
            edge_weight: Optional edge weights.

        Returns:
            Encoded node representations (N, hidden_dim).
        """
        # Input projection
        h = self.input_proj(x)  # (N, T, F) -> (N, T, hidden_dim)

        # Stacked STBlocks
        for block in self.blocks:
            h = block(h, edge_index, edge_weight)

        # Temporal pooling: (N, T, C) -> (N, C, T) -> (N, C, 1) -> (N, C)
        h = h.permute(0, 2, 1)  # (N, C, T)
        h = self.temporal_pool(h)  # (N, C, 1)
        h = h.squeeze(-1)  # (N, C)

        return h
