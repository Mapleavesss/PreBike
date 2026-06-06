#!/usr/bin/env python3
"""End-to-end pipeline: ETL → Feature Engineering → Model → VRP → Visualization.

Usage:
    # Default config (202504 data)
    python scripts/run_pipeline.py

    # Override via Hydra CLI
    python scripts/run_pipeline.py model.hidden_dim=128 model.num_layers=4
"""

import sys
from pathlib import Path
from typing import Optional

import hydra
from omegaconf import DictConfig
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.logging import setup_logging
from src.utils.seed import set_seed
from src.utils.geo import latlng_to_utm, build_station_gdf

from src.etl.parser import TripDataParser
from src.etl.cleaner import TripCleaner
from src.etl.aggregator import HourlyAggregator

from src.features.temporal import TemporalFeatureEncoder
from src.features.knn_graph import KNNWeightMatrix
from src.features.graph_builder import PyGGraphBuilder

from src.models.stgnn.stgnn_model import STGNN

from src.optimization.problem import VRPInstance, compute_deficits, filter_active_stations
from src.optimization.depot import DepotSelector
from src.optimization.solver import VRPSolver
from src.optimization.cost import RebalancingCost

from src.evaluation.metrics import compute_all_metrics
from src.evaluation.compare import BaselineComparator
from src.visualization.heatmaps import plot_station_demand_heatmap

from src.models.baselines import (
    HistoricalAverage,
    ARIMABaseline,
    XGBoostBaseline,
    LSTMBaseline,
)
from src.visualization.errors import plot_error_distribution, plot_spatial_error_map
from src.visualization.routes import plot_vrp_routes_matplotlib

logger = setup_logging(__name__)


def run_etl(data_cfg) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Step 1-2: Parse, clean, aggregate trips. Returns hourly, station_meta, trips_df."""
    logger.info("=" * 60)
    logger.info("STEP 1-2: ETL Pipeline")

    csv_dir = Path(data_cfg.raw_dir)
    processed_dir = Path(data_cfg.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Load CSV(s)
    paths = []
    for month in data_cfg.months_train:
        csv_path = csv_dir / f"JC-{month}-citibike-tripdata.csv"
        if csv_path.exists():
            paths.append(csv_path)
        else:
            logger.warning(f"File not found: {csv_path}")

    if not paths:
        raise FileNotFoundError(f"No CSV files found in {csv_dir} for months {data_cfg.months_train}")

    parser = TripDataParser(chunk_size=data_cfg.chunk_size)
    df = parser.parse_all(paths)

    cleaner = TripCleaner()
    df = cleaner.drop_null_stations(df)
    df = cleaner.drop_zero_coords(df)
    df = cleaner.remove_short_trips(df, min_seconds=data_cfg.min_trip_seconds)

    # Station metadata
    station_meta = HourlyAggregator.extract_station_metadata(df)
    station_meta.to_parquet(processed_dir / "station_metadata.parquet")

    # Hourly aggregation
    aggregator = HourlyAggregator()
    hourly = aggregator.aggregate(df, freq="1h")
    hourly.to_parquet(processed_dir / "trips_hourly.parquet")

    logger.info(f"ETL complete: {len(hourly):,} hourly records, {len(station_meta)} stations")
    return hourly, station_meta, df


def run_weather_merge(
    hourly: pd.DataFrame,
    data_cfg,
) -> pd.DataFrame:
    """Step 2b: Load and merge weather features into hourly trip data.

    Loads pre-fetched Open-Meteo weather data, aligns to trip hours,
    and merges temperature, precipitation, wind speed, humidity columns
    into the hourly trip DataFrame.

    Args:
        hourly: Hourly trip data from ETL.
        data_cfg: Data configuration with paths.

    Returns:
        Hourly DataFrame with weather columns added.
    """
    logger.info("=" * 60)
    logger.info("STEP 2b: Weather Feature Merge")

    weather_path = Path(data_cfg.external_dir) / "weather_202503_202505.parquet"
    if not weather_path.exists():
        logger.warning(f"Weather data not found at {weather_path}. Skipping weather merge.")
        return hourly

    weather_df = pd.read_parquet(weather_path)
    logger.info(f"Loaded weather: {len(weather_df):,} records, columns: {weather_df.columns.tolist()}")

    # Merge weather onto hourly data by timestamp (both UTC)
    hourly_with_weather = hourly.merge(
        weather_df.reset_index().rename(columns={"index": "timestamp"}),
        on="timestamp",
        how="left",
    )

    # Fill any missing weather rows (should be rare)
    weather_cols = ["temperature_c", "precipitation_mm", "wind_speed_kmh", "humidity_pct"]
    for col in weather_cols:
        if col in hourly_with_weather.columns:
            missing = hourly_with_weather[col].isna().sum()
            if missing > 0:
                logger.info(f"  Filling {missing} missing {col} values with forward-fill")
                hourly_with_weather[col] = hourly_with_weather.groupby("station_id")[col].transform(
                    lambda s: s.ffill().bfill()
                )

    # Add weather columns to config tracking (so feature engineering picks them up)
    n_weather_cols = sum(1 for c in weather_cols if c in hourly_with_weather.columns)
    logger.info(f"Weather merge complete: {n_weather_cols} weather columns added, "
                f"total shape: {hourly_with_weather.shape}")

    return hourly_with_weather


def run_poi_od_features(
    hourly: pd.DataFrame,
    trips_df: pd.DataFrame,
    station_meta: pd.DataFrame,
    feat_cfg,
    data_cfg,
) -> pd.DataFrame:
    """Step 2c: Add POI distance features and OD flow features.

    Merged BEFORE time-based split so these features are available in all splits.
    Uses Haversine distance for POI (fast, no OSMnx download needed at runtime).
    Calls HourlyAggregator.build_od_features() for top-K destination flows.

    Returns:
        hourly DataFrame with new POI and OD columns added.
    """
    logger.info("=" * 60)
    logger.info("STEP 2c: POI + OD Feature Merge")

    from src.utils.geo import haversine_distance
    from ..src.etl.aggregator import HourlyAggregator

    station_ids = station_meta["station_id"].unique()

    # ── POI features: distance from each station to nearest POI of each type ──
    # Use pre-defined POI coordinates (no OSMnx download at runtime)
    POI_COORDS = {
        "subway": [
            ("Exchange Place", 40.7165, -74.0333),
            ("Journal Square", 40.7323, -74.0635),
            ("Grove Street", 40.7193, -74.0431),
            ("Newport", 40.7262, -74.0350),
            ("Harborside", 40.7213, -74.0365),
        ],
        "park": [
            ("Liberty State Park", 40.6893, -74.0560),
            ("Van Vorst Park", 40.7189, -74.0467),
            ("Hamilton Park", 40.7267, -74.0415),
            ("Lincoln Park", 40.7254, -74.0835),
            ("Berry Lane Park", 40.7161, -74.0610),
        ],
        "bus_stop": [
            ("JSQ Bus Terminal", 40.7327, -74.0639),
            ("Newport Centre Mall", 40.7271, -74.0347),
            ("Hoboken Terminal", 40.7368, -74.0318),
        ],
    }

    poi_rows = []
    for poi_type in feat_cfg.get("poi_types", ["subway"]):
        if poi_type not in POI_COORDS:
            logger.warning(f"No coordinates defined for POI type: {poi_type}")
            continue
        pois = POI_COORDS[poi_type]
        for _, row in station_meta.iterrows():
            station_id = row["station_id"]
            min_dist = min(
                haversine_distance(row["lat"], row["lng"], poi_lat, poi_lng)
                for _, poi_lat, poi_lng in pois
            )
            poi_rows.append({
                "station_id": station_id,
                "poi_type": poi_type,
                "dist_to_poi_m": round(min_dist, 1),
            })

    poi_df = pd.DataFrame(poi_rows)
    logger.info(f"POI distances computed: {len(poi_df)} rows, "
                f"types={feat_cfg.get('poi_types', [])}")

    # Merge POI features into hourly: one column per POI type
    for poi_type in feat_cfg.get("poi_types", []):
        type_dists = poi_df[poi_df["poi_type"] == poi_type][["station_id", "dist_to_poi_m"]]
        col_name = f"dist_{poi_type}_m"
        hourly = hourly.merge(
            type_dists.rename(columns={"dist_to_poi_m": col_name}),
            on="station_id", how="left",
        )
        # Fill missing with median
        if col_name in hourly.columns:
            median_val = hourly[col_name].median()
            hourly[col_name] = hourly[col_name].fillna(median_val)
            logger.info(f"  Added {col_name}: mean={hourly[col_name].mean():.0f}m, "
                        f"median={median_val:.0f}m")

    # ── OD flow features ──
    od_top_k = feat_cfg.get("od_top_k", 5)
    od_df = HourlyAggregator.build_od_features(trips_df, top_k=od_top_k)
    for k in range(1, od_top_k + 1):
        col = f"od_flow_{k}"
        if col in od_df.columns:
            hourly = hourly.merge(
                od_df[["station_id", col]], on="station_id", how="left"
            )
            hourly[col] = hourly[col].fillna(0.0)
    logger.info(f"OD flow features added: {od_top_k} columns")

    logger.info(f"POI + OD merge complete: {len(hourly.columns)} total columns")
    return hourly


def run_feature_engineering(
    hourly: pd.DataFrame,
    station_meta: pd.DataFrame,
    feat_cfg,
    data_cfg,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Step 3: Add temporal features, build KNN graph.

    Returns:
        enhanced_hourly, adjacency_matrix, station_ids_sorted
    """
    logger.info("=" * 60)
    logger.info("STEP 3: Feature Engineering")

    # Temporal encoding
    encoder = TemporalFeatureEncoder()
    hourly_feat = encoder.encode(hourly)
    hourly_feat = encoder.build_lag_features(hourly_feat, lags=feat_cfg.lags)
    logger.info(f"Temporal features added: {hourly_feat.shape}")

    # Build KNN spatial weight matrix
    station_ids_sorted = sorted(station_meta["station_id"].tolist())
    station_ids_str = [str(s) for s in station_ids_sorted]
    meta_indexed = station_meta.set_index("station_id").loc[station_ids_str].reset_index()

    coords_utm = np.array([
        latlng_to_utm(row["lat"], row["lng"])
        for _, row in meta_indexed.iterrows()
    ])

    knn_builder = KNNWeightMatrix(k=feat_cfg.knn_k, adaptive=feat_cfg.adaptive_knn)
    w, adj = knn_builder.build(coords_utm)
    logger.info(f"KNN graph: {adj.shape}, {adj.nnz} edges")

    return hourly_feat, adj, station_ids_str


def build_graph_splits(
    hourly_feat: pd.DataFrame,
    adj: np.ndarray,
    station_ids_sorted: list[str],
    model_cfg,
    data_cfg,
) -> dict[str, dict]:
    """Step 3b: Build time-based train/val/test graph splits.

    Uses PyGGraphBuilder.build_split() to split the data by time range,
    not random shuffling — critical for time series evaluation.

    Returns:
        dict: {'train': graph_dict, 'val': graph_dict, 'test': graph_dict}
    """
    logger.info("=" * 60)
    logger.info("Building time-based train/val/test splits")

    builder = PyGGraphBuilder()

    # Read split dates from config
    split_dates = {
        "train": (data_cfg.get("split_train", ["2025-03-01", "2025-04-15"])[0],
                  data_cfg.get("split_train", ["2025-03-01", "2025-04-15"])[1]),
        "val":   (data_cfg.get("split_val", ["2025-04-16", "2025-04-22"])[0],
                  data_cfg.get("split_val", ["2025-04-16", "2025-04-22"])[1]),
        "test":  (data_cfg.get("split_test", ["2025-04-23", "2025-04-30"])[0],
                  data_cfg.get("split_test", ["2025-04-23", "2025-04-30"])[1]),
    }

    splits = builder.build_split(
        demand=hourly_feat,
        station_adj=adj,
        split_dates=split_dates,
        T_in=model_cfg.T_in,
        T_out=model_cfg.T_out,
    )

    for name, gd in splits.items():
        if gd["x"] is not None:
            logger.info(f"  {name}: x={gd['x'].shape}, y={gd['y'].shape}")
        else:
            logger.info(f"  {name}: empty (no samples)")

    # Save splits for reproducibility
    processed_dir = Path(data_cfg.processed_dir)
    for name, gd in splits.items():
        if gd["x"] is not None:
            torch.save(gd, processed_dir / f"graph_{name}.pt")

    return splits


def train_model(
    train_graph: dict,
    val_graph: dict,
    model_cfg,
) -> tuple[STGNN, str]:
    """Step 4: Train ST-GNN using Lightning Trainer with train/val splits.

    Args:
        train_graph: Graph dict for training split.
        val_graph: Graph dict for validation split.
        model_cfg: Model configuration.

    Returns:
        Tuple of (trained_model, checkpoint_path).
    """
    logger.info("=" * 60)
    logger.info("STEP 4: Training ST-GNN with Lightning Trainer")

    from lightning import Trainer
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # --- Prepare DataLoaders ---
    # Phase 2 fix: batch by num_stations (262) instead of full dataset.
    # Each batch contains exactly one time-window's worth of all stations,
    # so edge_index [0..261] correctly indexes all samples in the batch.
    # No shuffle for time series. drop_last=True avoids incomplete batches
    # where edge_index would reference stations beyond the batch.
    num_stations = int(train_graph["edge_index"].max().item()) + 1

    def _make_loader(gd: dict, batch_size: int, shuffle: bool) -> DataLoader:
        if gd["x"] is None or len(gd["x"]) == 0:
            return None
        dataset = TensorDataset(gd["x"], gd["y"])
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                          num_workers=0, drop_last=True)

    train_loader = _make_loader(train_graph, num_stations, shuffle=False)
    val_loader = _make_loader(val_graph, num_stations, shuffle=False)

    if train_loader is None:
        raise ValueError("Training graph is empty — cannot train model.")

    n_train = len(train_loader.dataset) if train_loader else 0
    n_val = len(val_loader.dataset) if val_loader else 0
    n_batches = len(train_loader)
    logger.info(f"DataLoaders ready: train={n_train:,} samples ({n_batches} batches/epoch), "
                f"val={n_val:,} samples, batch_size={num_stations}")

    # --- Initialize model ---
    model = STGNN(
        node_feat_dim=train_graph["x"].shape[-1],
        hidden_dim=model_cfg.hidden_dim,
        num_layers=model_cfg.num_layers,
        T_in=model_cfg.T_in,
        T_out=model_cfg.T_out,
        kernel_size=model_cfg.kernel_size,
        dropout=model_cfg.dropout,
        lr=model_cfg.lr,
        weight_decay=model_cfg.weight_decay,
        adj_smoothness_lambda=model_cfg.adj_smoothness_lambda,
    )

    # Register graph structure on the model so it can use it in every forward pass
    model.register_graph(train_graph["edge_index"], train_graph["edge_weight"])
    logger.info("Graph structure registered on model")

    # --- Callbacks ---
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        filename="stgnn-{epoch:03d}-{val_loss:.4f}",
    )
    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        patience=model_cfg.patience,
        mode="min",
    )

    # --- Trainer ---
    trainer = Trainer(
        max_epochs=model_cfg.max_epochs,
        accelerator="cuda",
        devices=1,
        log_every_n_steps=50,
        enable_progress_bar=True,
        callbacks=[checkpoint_callback, early_stop_callback],
    )

    trainer.fit(model, train_loader, val_loader)

    best_ckpt = checkpoint_callback.best_model_path
    logger.info(f"Training complete! Best checkpoint: {best_ckpt}")
    logger.info(f"Best val_loss: {checkpoint_callback.best_model_score.item():.4f}")

    return model, best_ckpt


def run_inference(
    model: STGNN,
    graph_dict: dict,
) -> np.ndarray:
    """Generate predictions on a given graph split."""
    model.eval()
    if graph_dict["x"] is None or len(graph_dict["x"]) == 0:
        return np.array([])

    device = next(model.parameters()).device

    with torch.no_grad():
        x = graph_dict["x"].to(device)
        y_pred = model(x)

    return y_pred.cpu().numpy()


def run_baselines(
    train_graph: dict,
    val_graph: dict,
    test_graph: dict,
    output_dir: Path,
) -> pd.DataFrame:
    """Step 5b: Run all baseline models and produce comparison table.

    Args:
        train_graph: Graph dict for training split.
        val_graph: Graph dict for validation split.
        test_graph: Graph dict for test split.
        output_dir: Directory to save results.

    Returns:
        DataFrame with (model, RMSE, MAE, R2, train_time) rows.
    """
    logger.info("=" * 60)
    logger.info("STEP 5b: Baseline Model Comparison")

    comparator = BaselineComparator()
    y_test = test_graph["y"].numpy().ravel() if hasattr(test_graph["y"], "numpy") else np.asarray(test_graph["y"]).ravel()

    baselines = [
        ("Historical Average", HistoricalAverage()),
        ("ARIMA(1,0,1)", ARIMABaseline(order=(1, 0, 1))),
        ("XGBoost", XGBoostBaseline(n_estimators=200)),
        ("LSTM", LSTMBaseline(hidden_dim=64, max_epochs=50, patience=5)),
    ]

    for name, model in baselines:
        logger.info(f"--- {name} ---")
        import time
        t0 = time.time()
        try:
            model.fit(train_graph, val_graph=(val_graph if name == "LSTM" else None))
            preds = model.predict(test_graph)
            elapsed = time.time() - t0
            comparator.add_result(name, y_test, preds.ravel(), train_time_s=round(elapsed, 1))
            logger.info(f"  Done in {elapsed:.1f}s")
        except Exception as e:
            logger.error(f"  {name} failed: {e}", exc_info=True)

    comparison_df = comparator.to_dataframe()
    logger.info(f"\nBaseline comparison:\n{comparison_df.to_string()}")

    csv_path = output_dir / "baseline_comparison.csv"
    comparison_df.to_csv(csv_path)
    logger.info(f"Comparison table saved to {csv_path}")

    return comparator


def run_vrp_optimization(
    predictions: np.ndarray,
    targets: np.ndarray,
    station_meta: pd.DataFrame,
    station_ids_sorted: list[str],
    distance_matrix: Optional[np.ndarray],
    vrp_cfg,
    processed_dir: Path,
) -> dict:
    """Step 6: Compute deficits and solve VRP.

    Args:
        predictions: (N_samples,) or (N_samples, 1) model predictions.
        targets: (N_samples,) or (N_samples, 1) true demand.
        station_meta: Station metadata DataFrame.
        station_ids_sorted: Sorted station ID list.
        distance_matrix: (N_stations, N_stations) road distance matrix.
        vrp_cfg: VRP configuration.
        processed_dir: Output directory.

    Returns:
        Dictionary with VRP results.
    """
    logger.info("=" * 60)
    logger.info("STEP 6: VRP Rebalancing Optimization")

    predictions = np.asarray(predictions).ravel()
    targets = np.asarray(targets).ravel()

    # Aggregate predictions to per-station average
    n_stations = len(station_ids_sorted)
    n_samples = len(predictions)
    n_samples_per_station = n_samples // n_stations

    # Truncate to multiple of n_stations for clean reshape
    usable = n_samples_per_station * n_stations
    station_preds = predictions[:usable].reshape(n_stations, n_samples_per_station).mean(axis=1)
    station_targets = targets[:usable].reshape(n_stations, n_samples_per_station).mean(axis=1)
    logger.info(f"VRP inputs: {n_samples} samples → {n_stations} stations × {n_samples_per_station} samples/station")

    # Station coordinates
    meta = station_meta.set_index("station_id").loc[station_ids_sorted].reset_index()

    # If no real distance matrix, use Euclidean approximation
    if distance_matrix is None:
        logger.info("  Computing Euclidean distance matrix...")
        dist = np.zeros((n_stations, n_stations))
        for i in tqdm(range(n_stations), desc="Distance matrix", unit="rows", ncols=80):
            lat1, lng1 = meta.iloc[i]["lat"], meta.iloc[i]["lng"]
            for j in range(n_stations):
                lat2, lng2 = meta.iloc[j]["lat"], meta.iloc[j]["lng"]
                dist[i, j] = np.sqrt(
                    ((lat1 - lat2) * 111_000) ** 2
                    + ((lng1 - lng2) * 111_000 * np.cos(np.radians((lat1 + lat2) / 2))) ** 2
                )
        distance_matrix = dist

    # Select depots
    gdf = build_station_gdf(
        meta["station_id"].tolist(),
        meta["lat"].tolist(),
        meta["lng"].tolist(),
    )
    gdf["capacity"] = 0  # No capacity info available

    depot_selector = DepotSelector(method=vrp_cfg.depot_method)
    depot_ids = depot_selector.select(gdf, n_depots=vrp_cfg.n_depots)
    depot_indices = [station_ids_sorted.index(did) for did in depot_ids]

    # Compute deficits
    deficits = compute_deficits(
        station_preds,
        current_inventory=station_targets,
        threshold=vrp_cfg.deficit_threshold,
    )

    # Build VRP instance
    instance = VRPInstance(
        station_ids=station_ids_sorted,
        lons=meta["lng"].values,
        lats=meta["lat"].values,
        deficits=deficits,
        distance_matrix=distance_matrix,
        vehicle_capacity=vrp_cfg.vehicle_capacity,
        num_vehicles=vrp_cfg.num_vehicles,
        depot_indices=depot_indices,
        depot_count=len(depot_indices),
    )

    # Filter to active stations
    active_instance = filter_active_stations(instance, threshold=vrp_cfg.deficit_threshold)
    n_active = len(active_instance.station_ids) - len(active_instance.depot_indices)
    logger.info(f"Active stations (|deficit| >= {vrp_cfg.deficit_threshold}): {n_active}")

    if n_active == 0:
        logger.info("No stations need rebalancing. Skipping VRP.")
        return {"message": "No rebalancing needed"}

    # Solve VRP
    solver = VRPSolver(
        first_solution_strategy=vrp_cfg.first_solution_strategy,
        local_search_metaheuristic=vrp_cfg.local_search_metaheuristic,
        time_limit_seconds=vrp_cfg.time_limit_seconds,
    )
    solution = solver.solve(active_instance)

    # Cost analysis
    cost_metrics = RebalancingCost.compute_all_metrics(
        solution,
        active_instance.deficits,
        active_instance.station_ids,
        active_instance.distance_matrix,
        vrp_cfg.cost_per_bike_km,
    )
    logger.info(f"Cost analysis: {cost_metrics}")

    # Visualize routes
    active_gdf = build_station_gdf(
        active_instance.station_ids,
        active_instance.lats.tolist(),
        active_instance.lons.tolist(),
    )
    plot_vrp_routes_matplotlib(
        solution,
        active_instance.deficits,
        active_gdf,
        depot_ids,
        output_path="outputs/figures/vrp_routes.png",
    )

    return {
        "solution": solution,
        "cost_metrics": cost_metrics,
        "active_instance": active_instance,
        "depot_ids": depot_ids,
        "deficits": deficits,
    }


@hydra.main(config_path="../config", config_name="default", version_base="1.3")
def main(cfg: DictConfig):
    """Main pipeline entry point."""
    logger.info(f"Experiment: {cfg.experiment_name}")
    logger.info(f"Pipeline steps: [1]ETL [2]Features [3]Graph [4]Train [5]Eval [6]VRP [7]Viz")
    set_seed(cfg.seed)

    processed_dir = Path(cfg.data.processed_dir)
    output_dir = Path(cfg.data.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pbar = tqdm(total=10, desc="Pipeline", unit="step", ncols=80)

    # Step 1-2: ETL
    hourly, station_meta, trips_df = run_etl(cfg.data)
    pbar.update(1)

    # Step 2b: Weather merge
    if cfg.features.get("use_weather", True):
        hourly = run_weather_merge(hourly, cfg.data)
    else:
        logger.info("Weather features disabled (use_weather=false). Skipping weather merge.")
    pbar.update(1)

    # Step 2c: POI + OD features (Phase 3.1)
    hourly = run_poi_od_features(hourly, trips_df, station_meta, cfg.features, cfg.data)
    pbar.update(1)

    # Step 3: Feature engineering + KNN
    hourly_feat, adj, station_ids_sorted = run_feature_engineering(
        hourly, station_meta, cfg.features, cfg.data,
    )
    pbar.update(1)

    # Step 3b: Build time-based graph splits
    splits = build_graph_splits(hourly_feat, adj, station_ids_sorted, cfg.model, cfg.data)
    pbar.update(1)

    train_graph = splits.get("train", {})
    val_graph = splits.get("val", {})
    test_graph = splits.get("test", {})

    # Step 4: Train with proper train/val splits
    if train_graph.get("x") is None or len(train_graph["x"]) == 0:
        raise ValueError("Training split is empty. Check split_dates or data availability.")
    if val_graph.get("x") is None or len(val_graph["x"]) == 0:
        logger.warning("Validation split empty — will still train but without validation monitoring.")
        val_graph = train_graph  # use training loss as proxy

    model, ckpt_path = train_model(train_graph, val_graph, cfg.model)
    pbar.update(1)

    # Step 5: Evaluate on TEST split (not training data)
    if test_graph.get("x") is not None and len(test_graph["x"]) > 0:
        logger.info("=" * 60)
        logger.info("STEP 5: Evaluation on TEST split")
        predictions = run_inference(model, test_graph)
        targets = test_graph["y"].numpy()
        metrics = compute_all_metrics(targets, predictions)
        logger.info(f"Test set metrics: {metrics.to_dict()}")
    else:
        logger.warning("Test split empty — evaluating on training data instead")
        eval_graph = train_graph if train_graph.get("x") is not None else val_graph
        predictions = run_inference(model, eval_graph)
        targets = eval_graph["y"].numpy()
        metrics = compute_all_metrics(targets, predictions)
        logger.info(f"Training set metrics (no test split): {metrics.to_dict()}")
    pbar.update(1)

    # Step 5b: Run baselines on test split
    if test_graph.get("x") is not None and len(test_graph["x"]) > 0:
        comparator = run_baselines(train_graph, val_graph, test_graph, output_dir)
        # Add ST-GNN to the same comparator
        comparator.add_result("ST-GNN", targets.ravel(), predictions.ravel())
        full_comparison = comparator.to_dataframe()
        logger.info(f"\n{'='*60}\nFULL MODEL COMPARISON:\n{full_comparison.to_string()}")
        full_comparison.to_csv(output_dir / "full_comparison.csv")
    else:
        logger.info("Skipping baselines (no test split)")
    pbar.update(1)

    # Step 6: VRP (use approximate Euclidean distance matrix since road network not loaded)
    vrp_results = run_vrp_optimization(
        predictions, targets, station_meta, station_ids_sorted,
        distance_matrix=None,
        vrp_cfg=cfg.vrp,
        processed_dir=processed_dir,
    )
    pbar.update(1)

    # Step 7: Visualizations
    logger.info("=" * 60)
    logger.info("STEP 7: Visualizations")
    gdf = build_station_gdf(
        station_ids_sorted,
        station_meta.set_index("station_id").loc[station_ids_sorted]["lat"].tolist(),
        station_meta.set_index("station_id").loc[station_ids_sorted]["lng"].tolist(),
    )

    # Station-level average predictions for heatmap
    n_stations = len(station_ids_sorted)
    n_samples = len(predictions)
    if n_samples >= n_stations:
        n_per = n_samples // n_stations
        usable = n_per * n_stations
        station_preds = predictions[:usable].reshape(n_stations, n_per).mean(axis=1)
        station_targets = targets[:usable].reshape(n_stations, n_per).mean(axis=1)
    else:
        station_preds = np.zeros(n_stations)
        station_targets = np.zeros(n_stations)

    plot_station_demand_heatmap(
        gdf, station_preds,
        output_path="outputs/figures/predicted_demand.png",
    )
    plot_error_distribution(
        (targets - predictions).ravel(),
        output_path="outputs/figures/error_distribution.png",
    )
    plot_spatial_error_map(
        gdf,
        station_preds - station_targets,
        output_path="outputs/figures/spatial_errors.png",
    )

    # Save metrics
    import json
    metrics_dict = metrics.to_dict()
    metrics_dict.update({
        "n_stations": n_stations,
        "n_samples": n_samples,
        **vrp_results.get("cost_metrics", {}),
    })
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_dict, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")

    pbar.update(1)  # visualization step
    pbar.close()

    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE!")
    logger.info(f"Figures saved to outputs/figures/")
    logger.info(f"Metrics saved to {metrics_path}")
    return metrics_dict


if __name__ == "__main__":
    main()
