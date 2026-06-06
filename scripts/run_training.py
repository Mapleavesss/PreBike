"""Standalone training + evaluation script.

Bypasses Hydra to avoid Lightning + Hydra hang.
Loads cached graph data from data/processed/ and runs:
  Train → Eval → Baselines → VRP → Viz
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.logging import setup_logging

logger = setup_logging(__name__)


def main():
    logger.info("=" * 60)
    logger.info("Phase 3 Training (standalone)")

    data_dir = Path("data/processed")
    output_dir = Path("outputs")

    # ── Load cached data ──────────────────────────────────────────────
    train_gd = torch.load(data_dir / "graph_train.pt", weights_only=False)
    val_gd = torch.load(data_dir / "graph_val.pt", weights_only=False)
    test_gd = torch.load(data_dir / "graph_test.pt", weights_only=False)
    logger.info(f"Loaded: train={train_gd['x'].shape}, val={val_gd['x'].shape}, test={test_gd['x'].shape}")

    # ── Training ──────────────────────────────────────────────────────
    from lightning import Trainer
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from torch.utils.data import DataLoader, TensorDataset
    from src.models.stgnn.stgnn_model import STGNN

    torch.set_float32_matmul_precision("medium")

    num_stations = int(train_gd["edge_index"].max().item()) + 1

    def loader(gd, shuffle=False):
        if gd["x"] is None or len(gd["x"]) == 0:
            return None
        return DataLoader(
            TensorDataset(gd["x"], gd["y"]),
            batch_size=num_stations, shuffle=shuffle,
            num_workers=0, drop_last=True,
        )

    train_loader = loader(train_gd)
    val_loader = loader(val_gd)
    logger.info(f"Train: {len(train_loader)} batches/epoch, Val: {len(val_loader)} batches/epoch")

    model = STGNN(
        node_feat_dim=train_gd["x"].shape[-1],
        hidden_dim=64, num_layers=2,
        T_in=12, T_out=1, kernel_size=3,
        dropout=0.4, lr=0.001, weight_decay=0.0001,
        adj_smoothness_lambda=0,
    )
    model.register_graph(train_gd["edge_index"], train_gd["edge_weight"])
    param_count = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: {param_count:,} trainable params")

    callbacks = [
        ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=1,
                        filename="stgnn-{epoch:03d}-{val_loss:.4f}"),
        EarlyStopping(monitor="val_loss", patience=50, mode="min"),
    ]
    trainer = Trainer(
        max_epochs=200, accelerator="cuda", devices=1,
        log_every_n_steps=50, enable_progress_bar=False,
        callbacks=callbacks,
    )

    logger.info("Starting training...")
    trainer.fit(model, train_loader, val_loader)
    best_ckpt = trainer.checkpoint_callback.best_model_path
    best_val = trainer.checkpoint_callback.best_model_score.item()
    logger.info(f"Training complete! Best checkpoint: {best_ckpt} (val_loss={best_val:.4f})")

    # ── Load best checkpoint ──────────────────────────────────────────
    model = STGNN.load_from_checkpoint(best_ckpt)
    model.register_graph(test_gd["edge_index"], test_gd["edge_weight"])
    model.eval()
    device = next(model.parameters()).device

    with torch.no_grad():
        x_test = test_gd["x"].to(device)
        y_pred = model(x_test).cpu().numpy().ravel()
    y_true = test_gd["y"].numpy().ravel()
    logger.info(f"Inference: {len(y_pred)} samples")

    # ── Evaluation ────────────────────────────────────────────────────
    from src.evaluation.metrics import compute_metrics
    metrics = compute_metrics(y_true, y_pred, n_stations=num_stations)
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}
    logger.info(f"Test metrics: R²={metrics['r2']}, RMSE={metrics['rmse']}, MAE={metrics['mae']}")
    logger.info(f"  sMAPE={metrics['smape']}, MAPE={metrics['mape']}, EV={metrics['explained_variance']}")

    (output_dir / "metrics.json").write_text(
        __import__("json").dumps(metrics, indent=2)
    )
    logger.info(f"Saved: {output_dir / 'metrics.json'}")

    # ── Save predictions ──────────────────────────────────────────────
    np.savez(output_dir / "predictions" / "stgnn_test.npz", y_true=y_true, y_pred=y_pred)

    # ── Baselines ─────────────────────────────────────────────────────
    from src.models.baselines.historical_avg import HistoricalAverage, LSTMBaseline
    from src.evaluation.compare import BaselineComparator

    comparator = BaselineComparator()
    baselines = [
        ("Historical Average", HistoricalAverage()),
        ("XGBoost", None),  # skipped if xgboost not installed
        ("LSTM", LSTMBaseline(hidden_dim=64, max_epochs=50, patience=5)),
    ]

    X_train = train_gd["x"].numpy()
    y_train = train_gd["y"].numpy().ravel()
    X_val = val_gd["x"].numpy()
    y_val = val_gd["y"].numpy().ravel()
    X_test = test_gd["x"].numpy()

    rows = [{"model": "ST-GNN", **metrics}]
    for name, bm in baselines:
        if bm is None:
            continue
        logger.info(f"Running {name}...")
        import time
        t0 = time.time()
        try:
            bm.fit(X_train, y_train, X_val, y_val)
            y_hat = bm.predict(X_test)
            m = compute_metrics(y_true, np.asarray(y_hat).ravel(), n_stations=num_stations)
            t = time.time() - t0
            rows.append({"model": name, **{k: round(float(v), 4) for k, v in m.items()}, "train_time_s": round(t, 1)})
            logger.info(f"  {name}: R²={m['r2']:.4f}, RMSE={m['rmse']:.4f} ({t:.1f}s)")
        except Exception as e:
            logger.warning(f"  {name} failed: {e}")

    # Try XGBoost separately
    try:
        from src.models.baselines.xgboost_model import XGBoostBaseline
        import time
        t0 = time.time()
        xgb = XGBoostBaseline(n_estimators=200)
        xgb.fit(X_train, y_train, X_val, y_val)
        y_hat = xgb.predict(X_test)
        m = compute_metrics(y_true, np.asarray(y_hat).ravel(), n_stations=num_stations)
        t = time.time() - t0
        rows.append({"model": "XGBoost", **{k: round(float(v), 4) for k, v in m.items()}, "train_time_s": round(t, 1)})
        logger.info(f"  XGBoost: R²={m['r2']:.4f}, RMSE={m['rmse']:.4f} ({t:.1f}s)")
    except Exception as e:
        logger.warning(f"XGBoost failed: {e}")

    try:
        from src.models.baselines.arima import ARIMABaseline
        import time
        t0 = time.time()
        arima = ARIMABaseline(order=(1, 0, 1))
        arima.fit(X_train, y_train, X_val, y_val)
        y_hat = arima.predict(X_test)
        m = compute_metrics(y_true, np.asarray(y_hat).ravel(), n_stations=num_stations)
        t = time.time() - t0
        rows.append({"model": "ARIMA", **{k: round(float(v), 4) for k, v in m.items()}, "train_time_s": round(t, 1)})
        logger.info(f"  ARIMA: R²={m['r2']:.4f}, RMSE={m['rmse']:.4f} ({t:.1f}s)")
    except Exception as e:
        logger.warning(f"ARIMA failed: {e}")

    # ── Comparison table ──────────────────────────────────────────
    import pandas as pd
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "full_comparison.csv", index=False)
    logger.info(f"\n{comparison.to_string(index=False)}")

    # ── VRP ────────────────────────────────────────────────────────────
    from scripts.run_pipeline import run_vrp_optimization
    test_gd = torch.load(data_dir / "graph_test.pt", weights_only=False)
    station_meta = pd.read_parquet(data_dir / "station_metadata.parquet")

    with torch.no_grad():
        x_all = test_gd["x"].to(device)
        all_preds = model(x_all).cpu().numpy().ravel()
    all_targets = test_gd["y"].numpy().ravel()

    from omegaconf import OmegaConf
    vrp_cfg = OmegaConf.create({
        "vehicle_capacity": 25, "num_vehicles": 5, "n_depots": 3,
        "depot_method": "capacity_weighted", "deficit_threshold": 3,
        "time_limit_seconds": 300, "cost_per_bike_km": 1.0,
        "first_solution_strategy": "PATH_CHEAPEST_ARC",
        "local_search_metaheuristic": "GUIDED_LOCAL_STATIC_SEARCH",
    })
    processed_dir = data_dir

    from pathlib import Path as P
    station_ids_sorted = sorted(station_meta["station_id"].tolist())
    station_ids_str = [str(s) for s in station_ids_sorted]

    vrp_results = run_vrp_optimization(
        all_preds, all_targets, station_meta, station_ids_str,
        distance_matrix=None, vrp_cfg=vrp_cfg, processed_dir=processed_dir,
    )
    if vrp_results:
        logger.info(f"VRP: cost_reduction={vrp_results.get('cost_reduction_pct', 'N/A'):.2f}%")

    # ── Visualization ─────────────────────────────────────────────────
    from scripts.run_pipeline import run_visualization
    run_visualization(
        y_true, y_pred, station_meta, station_ids_str,
        all_preds, all_targets, vrp_results, output_dir,
    )
    logger.info(f"Figures saved to: {output_dir / 'figures'}/")
    logger.info("=" * 60)
    logger.info("Phase 3 complete!")


if __name__ == "__main__":
    main()
