"""Core neural network layers for spatio-temporal graph convolution.

Components:
    - GatedTemporalConv: 1D temporal convolution with GLU gating
    - SpatialGCN: Graph convolution with optional attention heads
    - STBlock: Combined spatial-temporal residual block
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv


class GatedTemporalConv(nn.Module):
    """1D temporal convolution with Gated Linear Unit (GLU) gating.

    Applies two parallel Conv1d layers: one for features (tanh activated)
    and one for the gate (sigmoid activated). The output is the element-wise
    product of the two, providing learned temporal gating.

    Reference: "Language Modeling with Gated Convolutional Networks" (Dauphin et al., 2017)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        padding: str = "same",
    ):
        """
        Args:
            in_channels: Number of input features.
            out_channels: Number of output features.
            kernel_size: Temporal convolution kernel size.
            dilation: Dilation factor for the convolution.
            padding: Padding mode ('same' maintains length).
        """
        super().__init__()

        # Feature convolution (tanh)
        self.conv_feat = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
        )
        # Gate convolution (sigmoid)
        self.conv_gate = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier uniform and biases to zero."""
        for conv in [self.conv_feat, self.conv_gate]:
            nn.init.xavier_uniform_(conv.weight)
            nn.init.zeros_(conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply gated temporal convolution.

        Args:
            x: Input tensor of shape (batch, channels, time)  or  (N, T, C).

        Returns:
            Gated output of shape (batch, out_channels, time).
        """
        # Ensure input is (N, C, T) format for Conv1d
        if x.dim() == 3:
            x = x.permute(0, 2, 1)  # (N, T, C) -> (N, C, T)

        feat = torch.tanh(self.conv_feat(x))
        gate = torch.sigmoid(self.conv_gate(x))
        out = feat * gate

        return out  # (N, C_out, T)


class SpatialGCN(nn.Module):
    """Spatial graph convolution with optional GAT attention.

    Uses GCNConv as the base, with an option to use multi-head GATConv
    for attention-weighted message passing.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_attention: bool = True,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        """
        Args:
            in_channels: Input feature dimension per node.
            out_channels: Output feature dimension per node.
            use_attention: If True, use GATConv; otherwise GCNConv.
            heads: Number of attention heads (GAT only).
            dropout: Dropout rate (GAT only).
        """
        super().__init__()
        self.use_attention = use_attention

        if use_attention:
            self.conv = GATConv(
                in_channels=in_channels,
                out_channels=out_channels // heads,
                heads=heads,
                dropout=dropout,
                concat=True,
            )
            self._out_channels = out_channels
        else:
            self.conv = GCNConv(
                in_channels=in_channels,
                out_channels=out_channels,
            )
            self._out_channels = out_channels

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply graph convolution.

        Args:
            x: Node features (N, in_channels).
            edge_index: Graph edge indices (2, E).
            edge_weight: Optional edge weights (E,).

        Returns:
            Updated node features (N, out_channels).
        """
        if self.use_attention:
            return self.conv(x, edge_index)
        else:
            return self.conv(x, edge_index, edge_weight)


class STBlock(nn.Module):
    """One spatio-temporal block: SpatialConv -> TemporalConv with residual connection.

    Architecture:
        Input (N, T, C)
            │
            ├──> SpatialGCN (applied per time step)
            │       │
            │       └──> ReLU + BN
            │
            ├──> GatedTemporalConv
            │       │
            │       └──> ReLU + Dropout
            │
            └──> Residual (skip) connection
                    │
                    v
            Output (N, T, C)
    """

    def __init__(
        self,
        hidden_dim: int,
        kernel_size: int = 3,
        dropout: float = 0.1,
        use_attention: bool = True,
        heads: int = 4,
    ):
        """
        Args:
            hidden_dim: Hidden dimension throughout the block.
            kernel_size: Temporal convolution kernel size.
            dropout: Dropout rate.
            use_attention: Use GAT attention in spatial conv.
            heads: Number of attention heads.
        """
        super().__init__()

        self.spatial_conv = SpatialGCN(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            use_attention=use_attention,
            heads=heads,
            dropout=dropout,
        )
        self.bn_spatial = nn.BatchNorm1d(hidden_dim)

        self.temporal_conv = GatedTemporalConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=kernel_size,
        )
        self.bn_temporal = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input (N, T, hidden_dim).
            edge_index: Graph edge indices (2, E).
            edge_weight: Optional edge weights.

        Returns:
            Output (N, T, hidden_dim).
        """
        N, T, C = x.shape

        # ---- Spatial: apply GCN per time step ----
        # Reshape to (N * T, C) for batch GCN
        h_spatial = x.reshape(N * T, C)
        h_spatial = self.spatial_conv(h_spatial, edge_index, edge_weight)
        h_spatial = self.bn_spatial(h_spatial)
        h_spatial = F.relu(h_spatial)
        h_spatial = h_spatial.reshape(N, T, C)

        # ---- Temporal: apply gated conv ----
        # GatedTemporalConv permutes (N,T,C)->(N,C,T) internally, returns (N,C_out,T)
        h_temporal = self.temporal_conv(h_spatial)  # (N, C, T)
        h_temporal = self.bn_temporal(h_temporal)   # BN1d expects (N, C, T) ✓
        h_temporal = F.relu(h_temporal)
        h_temporal = h_temporal.permute(0, 2, 1)    # (N, T, C)

        # ---- Residual + dropout ----
        out = x + self.dropout(h_temporal)
        return out
