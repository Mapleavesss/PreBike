"""MLP decoder readout from encoded representations to demand predictions."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPDecoder(nn.Module):
    """Multi-layer perceptron readout from hidden representation to output.

    Architecture:
        hidden_dim -> hidden_dim // 2 (ReLU + Dropout) -> output_dim
    """

    def __init__(
        self,
        hidden_dim: int,
        output_dim: int = 1,
        dropout: float = 0.1,
    ):
        """
        Args:
            hidden_dim: Input hidden dimension from encoder.
            output_dim: Output prediction dimension (default 1 for single-step).
            dropout: Dropout rate.
        """
        super().__init__()

        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Decode hidden representations to predictions.

        Args:
            h: Encoded node representations (N, hidden_dim).

        Returns:
            Predictions (N, output_dim).
        """
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        out = self.fc2(h)  # No activation — regression output
        return out
