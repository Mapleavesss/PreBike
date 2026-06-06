#!/usr/bin/env python3
"""Test ST-GNN model forward pass and shape correctness."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import numpy as np

from src.models.stgnn.layers import GatedTemporalConv, SpatialGCN, STBlock
from src.models.stgnn.encoder import SpatialTemporalEncoder
from src.models.stgnn.decoder import MLPDecoder
from src.models.stgnn.stgnn_model import STGNN


def test_gated_temporal_conv():
    print("=== Test: GatedTemporalConv ===")
    layer = GatedTemporalConv(in_channels=8, out_channels=16, kernel_size=3)
    x = torch.randn(4, 12, 8)  # (N, T, C)
    out = layer(x)
    print(f"  Input:  {x.shape}")
    print(f"  Output: {out.shape}")
    assert out.shape == (4, 16, 12), f"Expected (4, 16, 12), got {out.shape}"
    print("  PASS")


def test_spatial_gcn():
    print("\n=== Test: SpatialGCN ===")
    layer = SpatialGCN(in_channels=8, out_channels=16, use_attention=False)
    x = torch.randn(10, 8)
    edge_index = torch.randint(0, 10, (2, 30))
    out = layer(x, edge_index)
    print(f"  Input:  {x.shape}")
    print(f"  Output: {out.shape}")
    assert out.shape == (10, 16), f"Expected (10, 16), got {out.shape}"
    print("  PASS (GCN)")

    # Test GAT version
    layer_gat = SpatialGCN(in_channels=8, out_channels=16, use_attention=True, heads=4)
    out_gat = layer_gat(x, edge_index)
    print(f"  GAT Output: {out_gat.shape}")
    assert out_gat.shape == (10, 16), f"Expected (10, 16), got {out_gat.shape}"
    print("  PASS (GAT)")


def test_stblock():
    print("\n=== Test: STBlock ===")
    block = STBlock(hidden_dim=32, kernel_size=3, dropout=0.1)
    x = torch.randn(10, 12, 32)  # (N, T, C)
    edge_index = torch.randint(0, 10, (2, 40))
    out = block(x, edge_index)
    print(f"  Input:  {x.shape}")
    print(f"  Output: {out.shape}")
    assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"
    print("  PASS")


def test_encoder():
    print("\n=== Test: SpatialTemporalEncoder ===")
    encoder = SpatialTemporalEncoder(
        node_feat_dim=13,
        hidden_dim=64,
        num_layers=2,
        dropout=0.1,
    )
    x = torch.randn(10, 12, 13)  # (N, T_in, F)
    edge_index = torch.randint(0, 10, (2, 40))
    h = encoder(x, edge_index)
    print(f"  Input:  {x.shape}")
    print(f"  Output: {h.shape}")
    assert h.shape == (10, 64), f"Expected (10, 64), got {h.shape}"
    print("  PASS")


def test_decoder():
    print("\n=== Test: MLPDecoder ===")
    decoder = MLPDecoder(hidden_dim=64, output_dim=1, dropout=0.1)
    h = torch.randn(10, 64)
    y_hat = decoder(h)
    print(f"  Input:  {h.shape}")
    print(f"  Output: {y_hat.shape}")
    assert y_hat.shape == (10, 1), f"Expected (10, 1), got {y_hat.shape}"
    print("  PASS")


def test_stgnn_full():
    print("\n=== Test: STGNN (full model) ===")
    model = STGNN(
        node_feat_dim=13,
        hidden_dim=64,
        num_layers=2,
        T_in=12,
        T_out=1,
        dropout=0.1,
        lr=1e-3,
    )
    x = torch.randn(32, 12, 13)
    edge_index = torch.randint(0, 32, (2, 120))
    edge_weight = torch.rand(120)

    # Forward
    y_hat = model(x, edge_index, edge_weight)
    print(f"  Input:  {x.shape}")
    print(f"  Output: {y_hat.shape}")
    assert y_hat.shape == (32, 1), f"Expected (32, 1), got {y_hat.shape}"
    print("  PASS")

    # Test training step
    batch = (x, edge_index, edge_weight, torch.randn(32, 1))
    loss = model.training_step(batch, 0)
    print(f"  Training loss: {loss.item():.4f}")
    assert torch.isfinite(loss), "Loss is NaN or Inf"
    print("  Training step PASS")


if __name__ == "__main__":
    test_gated_temporal_conv()
    test_spatial_gcn()
    test_stblock()
    test_encoder()
    test_decoder()
    test_stgnn_full()
    print("\n" + "=" * 60)
    print("ALL MODEL TESTS PASSED!")
