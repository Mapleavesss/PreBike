"""Rebalancing cost computation and comparison."""

import numpy as np

from .solver import VRPSolution


class RebalancingCost:
    """Compute and compare rebalancing costs between baseline and optimized VRP."""

    @staticmethod
    def baseline_cost(
        deficits: np.ndarray,
        distance_matrix: np.ndarray,
        cost_per_bike_km: float = 1.0,
    ) -> float:
        """Naive baseline: each unit of deficit takes a direct trip from nearest depot.

        This assumes each bike is moved independently from a depot, ignoring
        route consolidation (worst-case bound).

        Args:
            deficits: Surplus/deficit per station.
            distance_matrix: Station-to-station distance matrix.
            cost_per_bike_km: Cost per bike-km.

        Returns:
            Total baseline cost.
        """
        depot_idx = 0  # Assume first node is depot
        total_bike_km = 0.0

        for i in range(1, len(deficits)):  # Skip depot
            abs_deficit = abs(deficits[i])
            if abs_deficit > 0:
                # Each bike unit travels from depot to station and back
                round_trip = distance_matrix[depot_idx, i] * 2
                total_bike_km += abs_deficit * round_trip / 1000  # km

        return total_bike_km * cost_per_bike_km

    @staticmethod
    def optimized_cost(
        solution: VRPSolution,
        deficits: np.ndarray,
        station_ids: list[str],
        cost_per_bike_km: float = 1.0,
    ) -> float:
        """Compute total cost of the optimized VRP solution.

        Args:
            solution: VRPSolution from solver.
            deficits: Surplus/deficit per station.
            station_ids: Station ID list corresponding to deficits.
            cost_per_bike_km: Cost per bike-km.

        Returns:
            Total optimized cost.
        """
        return solution.total_distance_km * cost_per_bike_km

    @staticmethod
    def reduction_rate(
        baseline: float,
        optimized: float,
    ) -> float:
        """Compute percentage reduction from baseline to optimized cost.

        Args:
            baseline: Baseline rebalancing cost.
            optimized: Optimized VRP cost.

        Returns:
            Percentage reduction (positive = improvement).
        """
        if baseline <= 0:
            return 0.0
        return (baseline - optimized) / baseline * 100

    @staticmethod
    def compute_all_metrics(
        solution: VRPSolution,
        deficits: np.ndarray,
        station_ids: list[str],
        distance_matrix: np.ndarray,
        cost_per_bike_km: float = 1.0,
    ) -> dict:
        """Compute comprehensive rebalancing metrics.

        Returns:
            Dictionary with all metrics.
        """
        baseline = RebalancingCost.baseline_cost(deficits, distance_matrix, cost_per_bike_km)
        optimized = RebalancingCost.optimized_cost(solution, deficits, station_ids, cost_per_bike_km)

        n_served = sum(len(r) for r in solution.routes)

        return {
            "baseline_cost": round(baseline, 2),
            "optimized_cost": round(optimized, 2),
            "cost_reduction_pct": round(RebalancingCost.reduction_rate(baseline, optimized), 2),
            "total_distance_km": round(solution.total_distance_km, 2),
            "num_routes": len(solution.routes),
            "stations_served": n_served,
            "solve_time_s": solution.solve_time_seconds,
            "is_optimal": solution.is_optimal,
        }
