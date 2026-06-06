"""PyTorch Geometric graph data builder from processed features.

Transforms Pandas/GeoPandas feature DataFrames into PyG HeteroData/Data
objects ready for model training.
"""

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix

from ..utils.logging import setup_logging

logger = setup_logging(__name__)


class PyGGraphBuilder:
    """Construct PyTorch Geometric Data objects from feature matrices.

    Produces a Data object with:
        - x: [N, T_in, F] node features
        - edge_index: [2, E] adjacency
        - edge_weight: [E] optional
        - y: [N, T_out] target demand
    """

    def build(
        self,
        demand: pd.DataFrame,
        station_adj: csr_matrix,
        station_features: pd.DataFrame | None = None,
        T_in: int = 12,
        T_out: int = 1,
        feature_cols: list[str] | None = None,
        target_col: str = "out_flow",
        station_id_col: str = "station_id",
        time_col: str = "timestamp",
    ) -> dict:
        """Build PyG-compatible graph data.

        Args:
            demand: Hourly demand DataFrame (from HourlyAggregator + TemporalFeatureEncoder).
            station_adj: Sparse adjacency matrix (N, N) from KNNWeightMatrix.
            station_features: Static station features DataFrame indexed by station_id.
            T_in: Number of input time steps.
            T_out: Number of output time steps.
            feature_cols: Columns to use as node features. If None, uses all
                          numeric columns except station_id, timestamp.
            target_col: Column name for the target variable.
            station_id_col: Column name for station ID.
            time_col: Column name for timestamp.

        Returns:
            dict with keys:
                'x': torch.Tensor [N, T_in, F] — node features
                'y': torch.Tensor [N, T_out] — target demand
                'edge_index': torch.LongTensor [2, E]
                'edge_weight': torch.Tensor [E]
                'station_ids': list of station IDs
                'timestamps': list of timestamps for each sample
        """
        # Get station order
        station_ids = sorted(demand[station_id_col].unique().tolist())
        station_ids_str = [str(s) for s in station_ids]
        n_stations = len(station_ids)

        # Sort by station and time
        demand = demand.sort_values([station_id_col, time_col]).reset_index(drop=True)

        # Determine feature columns
        if feature_cols is None:
            # Automatically select numeric features (exclude identifiers, meta)
            exclude = {station_id_col, time_col, target_col, "net_flow"}
            feature_cols = [
                c for c in demand.select_dtypes(include=[np.number]).columns
                if c not in exclude
            ]
        logger.info(f"Using {len(feature_cols)} feature columns: {feature_cols}")

        # Build sliding windows per station
        xs, ys, timestamps = [], [], []

        for sid in station_ids:
            station_data = demand[demand[station_id_col] == sid].reset_index(drop=True)
            values = station_data[feature_cols].values  # (T_station, F)
            target = station_data[target_col].values    # (T_station,)
            ts = station_data[time_col].values          # (T_station,)

            # Sliding windows
            n_samples = len(station_data) - T_in - T_out + 1
            for i in range(max(0, n_samples)):
                x_slice = values[i : i + T_in]            # (T_in, F)
                y_slice = target[i + T_in : i + T_in + T_out]  # (T_out,)
                xs.append(x_slice)
                ys.append(y_slice)
                timestamps.append(ts[i + T_in])  # prediction time

        if len(xs) == 0:
            raise ValueError(
                f"No sliding windows generated. Need at least T_in + T_out = {T_in + T_out} "
                f"time steps per station."
            )

        # Stack into tensors
        x_tensor = torch.tensor(np.stack(xs, axis=0), dtype=torch.float32)  # (N_samples, T_in, F)
        y_tensor = torch.tensor(np.stack(ys, axis=0), dtype=torch.float32)  # (N_samples, T_out)

        # Build edge_index from adjacency matrix
        coo = station_adj.tocoo()
        edge_index = torch.LongTensor(np.vstack([coo.row, coo.col]))
        edge_weight = torch.FloatTensor(coo.data)

        result = {
            "x": x_tensor,
            "y": y_tensor,
            "edge_index": edge_index,
            "edge_weight": edge_weight,
            "station_ids": station_ids_str,
            "n_stations": n_stations,
            "feature_cols": feature_cols,
            "timestamps": timestamps,
            "T_in": T_in,
            "T_out": T_out,
        }

        logger.info(
            f"Graph data built: x={x_tensor.shape}, y={y_tensor.shape}, "
            f"edge_index={edge_index.shape}, n_stations={n_stations}"
        )
        return result

    @staticmethod
    def to_pyg_data(graph_dict: dict):
        """Convert the dictionary output to a format suitable for training loops.

        Returns a list of (x, edge_index, edge_weight, y) tuples, one per time sample.
        """
        samples = []
        n = graph_dict["x"].shape[0]
        for i in range(n):
            samples.append((
                graph_dict["x"][i],           # (T_in, F)
                graph_dict["edge_index"],      # (2, E)
                graph_dict["edge_weight"],     # (E,)
                graph_dict["y"][i],            # (T_out,)
            ))
        return samples

    def build_split(
        self,
        demand: pd.DataFrame,
        station_adj: csr_matrix,
        split_dates: dict[str, tuple[str, str]],
        station_features: pd.DataFrame | None = None,
        T_in: int = 12,
        T_out: int = 1,
        feature_cols: list[str] | None = None,
        target_col: str = "out_flow",
        station_id_col: str = "station_id",
        time_col: str = "timestamp",
    ) -> dict[str, dict]:
        """Build time-based train/val/test splits from a single demand DataFrame.

        Splits by time range (not random shuffling) — critical for time series
        to avoid lookahead bias. Edge_index/edge_weight are shared across splits
        since the spatial graph structure is time-invariant.

        Args:
            demand: Hourly demand DataFrame (features already computed, weather merged).
            station_adj: Sparse adjacency matrix (N, N) from KNNWeightMatrix.
            split_dates: Dict mapping split name to (start_date, end_date) strings.
                Example:
                    {'train': ('2025-03-01', '2025-04-15'),
                     'val':   ('2025-04-16', '2025-04-22'),
                     'test':  ('2025-04-23', '2025-04-30')}
            station_features: Static station features (optional).
            T_in: Number of input time steps.
            T_out: Number of output time steps.
            feature_cols: Columns to use as node features. If None, auto-selects
                numeric columns excluding identifiers.
            target_col: Column name for the target variable.
            station_id_col: Column name for station ID.
            time_col: Column name for timestamp.

        Returns:
            dict: {split_name: graph_dict} where each graph_dict has keys:
                'x', 'y', 'edge_index', 'edge_weight', 'station_ids',
                'n_stations', 'feature_cols', 'timestamps', 'T_in', 'T_out'
        """
        station_ids = sorted(demand[station_id_col].unique().tolist())
        station_ids_str = [str(s) for s in station_ids]
        n_stations = len(station_ids)

        demand = demand.sort_values([station_id_col, time_col]).reset_index(drop=True)

        # Determine feature columns (excluding identifiers, meta)
        if feature_cols is None:
            exclude = {station_id_col, time_col, target_col, "net_flow"}
            feature_cols = [
                c for c in demand.select_dtypes(include=[np.number]).columns
                if c not in exclude
            ]

        # Build shared edge_index/edge_weight from adjacency matrix
        coo = station_adj.tocoo()
        edge_index = torch.LongTensor(np.vstack([coo.row, coo.col]))
        edge_weight = torch.FloatTensor(coo.data)

        results = {}
        for split_name, (start_date, end_date) in split_dates.items():
            logger.info(f"Building {split_name} split: {start_date} to {end_date}")

            # Filter by time range
            split_mask = (demand[time_col] >= start_date) & (demand[time_col] <= end_date)
            split_data = demand[split_mask].copy()

            if len(split_data) == 0:
                logger.warning(f"  No data for split '{split_name}' in range {start_date} to {end_date}")
                results[split_name] = {"x": None, "y": None, "n_samples": 0}
                continue

            # Build sliding windows per station
            xs, ys, timestamps = [], [], []
            min_samples_per_station = (T_in + T_out)

            for sid in station_ids:
                station_data = split_data[split_data[station_id_col] == sid].reset_index(drop=True)
                values = station_data[feature_cols].values  # (T_station, F)
                target = station_data[target_col].values    # (T_station,)
                ts = station_data[time_col].values

                n_samples = len(station_data) - T_in - T_out + 1
                for i in range(max(0, n_samples)):
                    x_slice = values[i: i + T_in]
                    y_slice = target[i + T_in: i + T_in + T_out]
                    xs.append(x_slice)
                    ys.append(y_slice)
                    timestamps.append(ts[i + T_in])

            if len(xs) == 0:
                logger.warning(
                    f"  No sliding windows for split '{split_name}'. "
                    f"Need >= {T_in + T_out} steps per station."
                )
                results[split_name] = {"x": None, "y": None, "n_samples": 0}
                continue

            x_tensor = torch.tensor(np.stack(xs, axis=0), dtype=torch.float32)
            y_tensor = torch.tensor(np.stack(ys, axis=0), dtype=torch.float32)

            graph_dict = {
                "x": x_tensor,
                "y": y_tensor,
                "edge_index": edge_index,
                "edge_weight": edge_weight,
                "station_ids": station_ids_str,
                "n_stations": n_stations,
                "feature_cols": feature_cols,
                "timestamps": timestamps,
                "T_in": T_in,
                "T_out": T_out,
            }

            logger.info(
                f"  {split_name}: x={x_tensor.shape}, y={y_tensor.shape}, "
                f"{len(xs)} samples across {n_stations} stations"
            )
            results[split_name] = graph_dict

        return results
