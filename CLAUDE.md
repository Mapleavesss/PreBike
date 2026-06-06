# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Multi-source spatio-temporal GNN for NYC Citi Bike (Jersey City) demand prediction + VRP rebalancing optimization. Research project targeting GIS/transportation journal submission.

**Stack**: PyTorch 2.6, PyTorch Geometric, Lightning, OR-Tools, OSMnx, PySAL, Hydra, Pandas/GeoPandas.

## Common commands

```bash
# Full pipeline (ETL→Features→Graph→Train→Eval→Baselines→VRP→Viz)
python scripts/run_pipeline.py

# Train with Hydra config overrides
python scripts/run_pipeline.py model.hidden_dim=128 model.num_layers=4

# Standalone training (bypasses Hydra — use when pipeline hangs, see Gotchas)
python scripts/run_training.py

# Quick inline training (most reliable)
python -c "
import torch; from lightning import Trainer
...
trainer.fit(model, train_loader, val_loader)
"

# Run only baselines comparison
python -c "from src.evaluation.compare import BaselineComparator; ..."

# Check latest training metrics
grep -E '^[0-9]+,[0-9]+,.*,.*,.*,.*,[0-9]' lightning_logs/version_N/metrics.csv | awk -F',' '{print \"epoch=\" \$1 \" val=\" \$7}'
```

## Architecture

```
ETL Pipeline                Feature Engineering           GNN Training            Evaluation & VRP
─────────────               ──────────────────           ────────────            ────────────────
downloader.py ─┐           temporal.py ─── lag/time ─┐  stgnn_model.py          metrics.py
parser.py     ├─ trips ──→  knn_graph.py ── KNN(5) ──┤  ├─ encoder.py           spatial_metrics.py
cleaner.py    │             poi_distance.py (dormant)  ├─→  │   ├─ STBlock × N    compare.py
aggregator.py ┘             graph_builder.py           │     │   │   ├─ SpatialGCN
weather.py ──→ weather merge ─────────────────────────┘     │   │   └─ GatedTemporalConv
                                                             │   └─ MLPDecoder
                                                             └─ Lightning Trainer
                                                                  │
                             VRP solver ←────────────────────────┘
                             solver.py + depot.py + cost.py
                             output: routes, cost_reduction%
```

**Pipeline steps** (in `scripts/run_pipeline.py`): ETL (parse+clean+aggregate) → Weather merge → Feature engineering (temporal+lags+KNN) → Time-based split → Train Lightning → Eval → Baselines → VRP → Viz.

**Data flow**: Raw monthly CSVs → hourly Parquet (119K rows, 262 stations) → sliding-window tensors `x=[N, 12, 18]`, `y=[N, 1]`, `edge_index=[2, 1310]` → train/val/test by time range (not random split).

## Critical constraints and footguns

### Hydra + Lightning hangs the pipeline
`accelerator="auto"` combined with `enable_progress_bar=True` and `log_every_n_steps=1` causes silent hangs when output is redirected. **Fix**: use `accelerator="cuda"`, `enable_progress_bar=False`, `log_every_n_steps=50`. For training, prefer inline `python -c` or `run_training.py` over the full Hydra pipeline.

### PyTorch 2.6 `torch.load` defaults to `weights_only=True`
Our graph data `.pt` files contain numpy datetime64 and scalar objects. Use `weights_only=False` for graph data files, `weights_only=True` for Lightning checkpoints:
```python
train_gd = torch.load("data/processed/graph_train.pt", weights_only=False)  # our data
ckpt = torch.load("lightning_logs/.../best.ckpt", weights_only=True)         # checkpoint
```

### STGNN checkpoint loading: register_graph BEFORE load_state_dict
The model initializes `edge_index` as `torch.empty(2, 0)`. Calling `load_from_checkpoint()` fails because the checkpoint has `edge_index=[2, 1310]`. Fix:
```python
model = STGNN(...)
model.register_graph(train_gd["edge_index"], train_gd["edge_weight"])  # FIRST
ckpt = torch.load(ckpt_path, weights_only=True)
model.load_state_dict(ckpt["state_dict"], strict=True)                  # THEN
```

### XGBoost + PyTorch/Lightning segfault in same process
Running XGBoost baseline after LSTM or PyTorch model in the same Python process causes exit code 139 on Windows+CUDA. **Workaround**: run baselines individually, collect results manually into CSV.

### ARIMA baseline fails on statsmodels ≥ 0.14
`ARIMA.fit(disp=0)` removed. Fix `src/models/baselines/arima.py`:
```python
try:
    model_fit = model.fit(disp=0)
except TypeError:
    model_fit = model.fit()
```

### batch_size must equal num_stations for GCN
GCNConv requires `edge_index` to index all stations in each batch. Pipeline sets `batch_size = num_stations = 262`, `shuffle=False` (time series), `drop_last=True` (avoid edge_index OOB). Never use random shuffle — time series evaluation requires temporal order.

### Time-based split, not random
Train/val/test are split by date ranges (config: `split_train`, `split_val`, `split_test`). Random splitting leaks future data into training. Current split: train=2025-03-01→04-15, val=04-16→04-22, test=04-23→04-30.

### Weather must be merged BEFORE splitting
Correct: ETL → merge weather → time-based split → train. Wrong: split first → weather only on some splits. Distribution mismatch breaks evaluation.

## Model architecture

- **SpatialGCN**: wraps `GATConv` (default, 4 heads) or `GCNConv`. Single edge type — no multi-relation support.
- **GatedTemporalConv**: Conv1d feat (tanh) × Conv1d gate (sigmoid), like GLU.
- **STBlock**: SpatialConv → TemporalConv → residual connection. Forward: `h = temporal(spatial(x, ei, ew), dim=time)`.
- **SpatialTemporalEncoder**: Linear projection → STBlock × N → temporal mean pooling.
- **MLPDecoder**: hidden_dim → hidden_dim/2 → 1 (single scalar per node).

Current Phase 3 config: `hidden_dim=64`, `num_layers=2`, `dropout=0.4`, `lr=0.001`, `weight_decay=1e-4`, `adj_smoothness_lambda=0` — 62K params, R²=0.38.

Loss: `MAE(ŷ, y) + λ * Σ_{(i,j)∈E} wᵢⱼ(ŷᵢ - ŷⱼ)²` (smoothness currently disabled: λ=0).

## Evolution and current state

| Phase | R² | RMSE | Key change | Problem solved |
|-------|----|------|-----------|---------------|
| 1 | 0.16 | 2.71 | Full-batch training (54K samples/batch) | Baseline |
| 2 | 0.32 | 2.44 | Per-station batching (262), 209 batches/epoch | Gradient updates: 118→6,688 |
| 3 | 0.38 | 2.33 | 474K→62K params, smoothness off, dropout↑ | Overfitting: 48%→~10% gap |

**Current rankings**: XGBoost (R²=0.55) > LSTM (0.42) > ST-GNN (0.38) > Historical Avg (0.15). GCN is not yet adding incremental value over non-spatial models.

## Next steps (from docs/phase3/PHASE3_RESULTS.md §10)

1. **Phase 3.1 — Feature enhancement** (low risk): wire `POIDistanceCalculator` into pipeline, add OD-flow features from trip data, expand `poi_types`. Target: R² 0.40-0.42.
2. **Phase 3.2 — Multi-view graph** (medium risk): add functional similarity graph (POI cosine similarity) parallel to KNN. Modify `SpatialGCN` to accept multiple edge sets, fuse via mean or learned weights. Target: R² 0.45-0.50.

## Unused but ready infrastructure

- `src/features/poi_distance.py` — `POIDistanceCalculator` supports arbitrary OSM POI types, never wired into pipeline. `caonfig/features.poi_types: ["subway"]` exists but isn't called.
- `src/features/spatial.py` — `RoadNetworkBuilder` computes OSM road distances via Dijkstra. Used for VRP distance matrix but not for graph adjacency.
- `src/evaluation/spatial_metrics.py` — `compute_morans_i()`, `compute_lisa()` — implemented but never called. Ready for Phase 2 GIS analysis.

## Key files

| File | Role |
|------|------|
| `scripts/run_pipeline.py` | Main entry point, all 7 pipeline steps |
| `scripts/run_training.py` | Standalone training (bypasses Hydra) |
| `config/default.yaml` | All hyperparameters, split dates, feature flags |
| `src/models/stgnn/layers.py` | GatedTemporalConv, SpatialGCN, STBlock |
| `src/models/stgnn/stgnn_model.py` | STGNN LightningModule, loss, optimizer |
| `src/features/graph_builder.py` | Sliding window + time-based split → PyG tensors |
| `src/features/knn_graph.py` | KNN spatial weight matrix (PySAL) |
| `src/etl/aggregator.py` | Trip-level → hourly per-station aggregation |
| `src/evaluation/metrics.py` | `compute_all_metrics()` → RMSE/MAE/sMAPE/R² |
| `docs/phase2/PHASE2_RESULTS.md` | Phase 2 experiment details |
| `docs/phase3/PHASE3_RESULTS.md` | Phase 3 experiment + repair direction analysis |
| `ROADMAP.md` | Full project roadmap (3 phases, milestones) |
