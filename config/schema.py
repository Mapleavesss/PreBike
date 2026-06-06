"""Pydantic/dataclass configuration schema for experiment reproducibility."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class DataConfig:
    """Data paths and processing parameters."""
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    external_dir: Path = Path("data/external")
    splits_dir: Path = Path("data/splits")
    output_dir: Path = Path("outputs")

    months_train: list[str] = field(default_factory=lambda: ["202504"])
    months_val: list[str] = field(default_factory=lambda: [])
    months_test: list[str] = field(default_factory=lambda: [])

    crs_geographic: str = "EPSG:4326"
    crs_projected: str = "EPSG:32618"  # UTM zone 18N (NYC / NJ)
    chunk_size: int = 500_000
    min_trip_seconds: int = 60


@dataclass
class FeatureConfig:
    """Spatial and temporal feature engineering parameters."""
    agg_freq: str = "1h"
    lags: list[int] = field(default_factory=lambda: [1, 2, 3, 24, 168])
    knn_k: int = 5
    adaptive_knn: bool = False
    poi_types: list[str] = field(default_factory=lambda: ["subway"])
    station_buffer_m: int = 1000  # buffer for POI search


@dataclass
class ModelConfig:
    """ST-GNN model hyperparameters."""
    node_feat_dim: int = 18
    hidden_dim: int = 64
    num_layers: int = 3
    T_in: int = 12       # input time steps (hours)
    T_out: int = 1       # output time steps (hours)
    kernel_size: int = 3
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-5
    adj_smoothness_lambda: float = 0.01
    batch_size: int = 32
    max_epochs: int = 200
    patience: int = 20


@dataclass
class VRPConfig:
    """VRP optimization parameters."""
    vehicle_capacity: int = 25      # max bikes per vehicle
    num_vehicles: int = 5
    n_depots: int = 3
    depot_method: str = "capacity_weighted"  # or "kmeans_centroid", "max_centrality"
    deficit_threshold: int = 3      # ignore stations with |deficit| < this
    time_limit_seconds: int = 300
    cost_per_bike_km: float = 1.0
    first_solution_strategy: str = "PATH_CHEAPEST_ARC"
    local_search_metaheuristic: str = "GUIDED_LOCAL_SEARCH"


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""
    name: str = "default"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    vrp: VRPConfig = field(default_factory=VRPConfig)
