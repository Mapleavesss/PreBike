"""VRP problem definition: formulation, instance builder, demand calculator."""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class VRPInstance:
    """Encapsulates all input data for a capacitated VRP.

    Data fields:
        station_ids: List of station IDs (including depots at front).
        lons, lats: Coordinate arrays (ordered same as station_ids).
        deficits: Net surplus/deficit per station (positive=pickup, negative=dropoff).
        distance_matrix: (N, N) road-network distances in meters.
        vehicle_capacity: Max bikes a vehicle can carry.
        num_vehicles: Number of available vehicles.
        depot_indices: Indices of depot stations within station_ids.
        depot_count: Number of depot nodes (usually 1, can be multiple).
    """
    station_ids: list[str]
    lons: np.ndarray
    lats: np.ndarray
    deficits: np.ndarray
    distance_matrix: np.ndarray
    vehicle_capacity: int = 25
    num_vehicles: int = 5
    depot_indices: list[int] = field(default_factory=lambda: [0])
    depot_count: int = 1

    def __post_init__(self):
        assert len(self.station_ids) == len(self.lons) == len(self.lats) == len(self.deficits)
        n = len(self.station_ids)
        assert self.distance_matrix.shape == (n, n), (
            f"Distance matrix shape {self.distance_matrix.shape} doesn't match {n} nodes"
        )


class VRPBuilder:
    """Build OR-Tools routing model from a VRPInstance."""

    @staticmethod
    def create_distance_callback(distance_matrix: np.ndarray) -> Callable:
        """Create a distance callback for OR-Tools.

        Args:
            distance_matrix: (N, N) distance matrix.

        Returns:
            Callable function(index_i, index_j) -> distance_in_meters.
        """
        def distance_callback(from_index: int, to_index: int) -> float:
            return float(distance_matrix[from_index][to_index])
        return distance_callback

    @staticmethod
    def create_demand_callback(deficits: np.ndarray) -> Callable:
        """Create a demand callback for OR-Tools.

        Positive = pickup (remove bikes from station), negative = dropoff (add bikes).
        Depots have 0 demand.

        Args:
            deficits: Array of net deficits per node.

        Returns:
            Callable function(index) -> demand.
        """
        def demand_callback(from_index: int) -> float:
            return float(deficits[from_index])
        return demand_callback


def compute_deficits(
    predicted_demand: np.ndarray,
    current_inventory: np.ndarray | None = None,
    station_capacity: np.ndarray | None = None,
    threshold: int = 3,
) -> np.ndarray:
    """Compute net surplus/deficit for each station.

    deficit = predicted_demand - current_inventory
    If positive: station needs bikes removed (surplus).
    If negative: station needs bikes added (deficit).

    Args:
        predicted_demand: Expected demand in next hour per station.
        current_inventory: Current bikes at each station. If None, uses 0.
        station_capacity: Max capacity per station. If None, no cap.
        threshold: Minimum |deficit| to include in VRP.

    Returns:
        deficits array, with values below threshold zeroed.
    """
    if current_inventory is None:
        current_inventory = np.zeros_like(predicted_demand)

    deficits = predicted_demand - current_inventory

    if station_capacity is not None:
        # Clamp surplus to available dock space
        deficits = np.clip(deficits, -station_capacity, station_capacity)

    # Zero out values below threshold
    deficits[np.abs(deficits) < threshold] = 0

    return deficits


def filter_active_stations(
    instance: VRPInstance,
    threshold: int = 3,
) -> VRPInstance:
    """Filter out stations with |deficit| < threshold, keeping only active nodes.

    Returns a new VRPInstance with depots and non-zero-deficit stations.
    """
    active_mask = np.abs(instance.deficits) >= threshold

    # Always keep depot stations
    for d_idx in instance.depot_indices:
        active_mask[d_idx] = True

    indices = np.where(active_mask)[0]
    filtered = VRPInstance(
        station_ids=[instance.station_ids[i] for i in indices],
        lons=instance.lons[indices],
        lats=instance.lats[indices],
        deficits=instance.deficits[indices],
        distance_matrix=instance.distance_matrix[np.ix_(indices, indices)],
        vehicle_capacity=instance.vehicle_capacity,
        num_vehicles=instance.num_vehicles,
        depot_indices=[i for i, idx in enumerate(indices) if idx in instance.depot_indices],
        depot_count=instance.depot_count,
    )
    return filtered
