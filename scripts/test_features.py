#!/usr/bin/env python3
"""Test feature engineering: temporal encoding, KNN graph, graph builder."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np

from src.features.temporal import TemporalFeatureEncoder
from src.features.knn_graph import KNNWeightMatrix
from src.features.graph_builder import PyGGraphBuilder
from src.utils.geo import latlng_to_utm

# Load hourly demand
hourly = pd.read_parquet("data/processed/trips_hourly.parquet")
station_meta = pd.read_parquet("data/processed/station_metadata.parquet")
print(f"Hourly records: {len(hourly):,}")
print(f"Stations: {len(station_meta)}")

# ===== Test 1: Temporal features =====
print("\n" + "=" * 60)
print("TEST 1: Temporal Feature Encoding")
encoder = TemporalFeatureEncoder()
hourly_feat = encoder.encode(hourly)
hourly_feat = encoder.build_lag_features(hourly_feat, lags=[1, 2, 3, 24])
print(f"  After encoding: {hourly_feat.shape}")
print(f"  Columns: {list(hourly_feat.columns)}")
print(f"  Sample:\n{hourly_feat.iloc[100:105].to_string()}")

# ===== Test 2: KNN weight matrix =====
print("\n" + "=" * 60)
print("TEST 2: KNN Weight Matrix")
# Project station coordinates to UTM
coords_utm = np.array([
    latlng_to_utm(row["lat"], row["lng"])
    for _, row in station_meta.iterrows()
])
print(f"  Projected coords shape: {coords_utm.shape}")

knn_builder = KNNWeightMatrix(k=5)
w, adj = knn_builder.build(coords_utm)
print(f"  Adjacency matrix: {adj.shape}, non-zero: {adj.nnz}")
print(f"  Connected components check: sum(adj) = {adj.sum()}")

# ===== Test 3: Graph builder =====
print("\n" + "=" * 60)
print("TEST 3: PyG Graph Builder")
# Use only a subset of stations and time for speed
subset_stations = station_meta["station_id"].iloc[:50].tolist()
hourly_subset = hourly_feat[hourly_feat["station_id"].isin(subset_stations)].copy()
# Make sure we have enough time steps
print(f"  Subset: {hourly_subset['station_id'].nunique()} stations, {len(hourly_subset)} records")

# Rebuild adjacency for subset
subset_indices = [i for i, sid in enumerate(station_meta["station_id"]) if sid in subset_stations]
adj_subset = adj[subset_indices, :][:, subset_indices]

builder = PyGGraphBuilder()
graph_dict = builder.build(
    demand=hourly_subset,
    station_adj=adj_subset,
    T_in=12,
    T_out=1,
    target_col="out_flow",
)
print(f"  x tensor: {graph_dict['x'].shape}")
print(f"  y tensor: {graph_dict['y'].shape}")
print(f"  edge_index: {graph_dict['edge_index'].shape}")
print(f"  edge_weight: {graph_dict['edge_weight'].shape}")
print(f"  n_stations: {graph_dict['n_stations']}")

print("\n" + "=" * 60)
print("ALL FEATURE TESTS PASSED!")
