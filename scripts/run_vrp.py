#!/usr/bin/env python3
"""Standalone VRP solver from saved predictions.

Usage:
    python scripts/run_vrp.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np

from src.utils.logging import setup_logging
from src.utils.geo import latlng_to_utm, build_station_gdf
from src.optimization.problem import VRPInstance, compute_deficits, filter_active_stations
from src.optimization.depot import DepotSelector
from src.optimization.solver import VRPSolver
from src.optimization.cost import RebalancingCost
from src.visualization.routes import plot_vrp_routes_matplotlib

logger = setup_logging(__name__)


def main():
    """Load station metadata, compute deficits, solve VRP, visualize."""
    processed_dir = Path("data/processed")
    output_dir = Path("outputs/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load station metadata
    station_meta = pd.read_parquet(processed_dir / "station_metadata.parquet")
    station_ids = sorted(station_meta["station_id"].tolist())
    station_ids_str = [str(s) for s in station_ids]
    meta = station_meta.set_index("station_id").loc[station_ids_str].reset_index()

    logger.info(f"Loaded {len(station_ids)} stations")

    # Build approximate distance matrix (Euclidean)
    n = len(station_ids)
    dist = np.zeros((n, n))
    for i in range(n):
        lat1, lng1 = meta.iloc[i]["lat"], meta.iloc[i]["lng"]
        for j in range(n):
            if i == j:
                continue
            lat2, lng2 = meta.iloc[j]["lat"], meta.iloc[j]["lng"]
            # Fast approximate meters
            dx = (lng1 - lng2) * 111_000 * np.cos(np.radians((lat1 + lat2) / 2))
            dy = (lat1 - lat2) * 111_000
            dist[i, j] = np.sqrt(dx**2 + dy**2)

    logger.info(f"Distance matrix: {dist.shape}")

    # Simulate deficits for demonstration
    np.random.seed(42)
    deficits = np.random.randint(-15, 16, size=n)

    # Select depots
    gdf = build_station_gdf(
        station_ids_str, meta["lat"].tolist(), meta["lng"].tolist(),
    )
    depot_selector = DepotSelector(method="kmeans_centroid")
    depot_ids = depot_selector.select(gdf, n_depots=3)
    depot_indices = [station_ids_str.index(did) for did in depot_ids]
    logger.info(f"Depots: {depot_ids}")

    # Build VRP instance
    instance = VRPInstance(
        station_ids=station_ids_str,
        lons=meta["lng"].values,
        lats=meta["lat"].values,
        deficits=deficits,
        distance_matrix=dist,
        vehicle_capacity=25,
        num_vehicles=5,
        depot_indices=depot_indices,
        depot_count=len(depot_indices),
    )

    # Filter active stations
    active = filter_active_stations(instance, threshold=3)
    logger.info(
        f"Active: {len(active.station_ids)} nodes "
        f"({len(active.station_ids) - len(active.depot_indices)} stations + depots)"
    )

    # Solve
    solver = VRPSolver(time_limit_seconds=30)
    solution = solver.solve(active)

    if not solution.routes:
        logger.warning("No routes found. Try reducing threshold or increasing deficits.")
        return

    # Cost analysis
    metrics = RebalancingCost.compute_all_metrics(
        solution, active.deficits, active.station_ids,
        active.distance_matrix, cost_per_bike_km=1.0,
    )
    logger.info(f"VRP Results: {metrics}")

    # Visualize
    active_gdf = build_station_gdf(
        active.station_ids, active.lats.tolist(), active.lons.tolist(),
    )
    plot_vrp_routes_matplotlib(
        solution, active.deficits, active_gdf, depot_ids,
        output_path=output_dir / "vrp_routes.png",
    )
    logger.info(f"Route map saved to {output_dir / 'vrp_routes.png'}")


if __name__ == "__main__":
    main()
