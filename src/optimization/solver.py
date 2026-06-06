"""OR-Tools VRP solver wrapper with configurable search strategies."""

from dataclasses import dataclass, field
import time
import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from .problem import VRPInstance, VRPBuilder
from ..utils.logging import setup_logging

logger = setup_logging(__name__)


@dataclass
class VRPSolution:
    """Structured VRP solution output."""
    routes: list[list[tuple[str, float]]] = field(default_factory=list)
    """routes[k] = [(station_id, load_after_visit), ...] for vehicle k"""

    route_loads: list[list[float]] = field(default_factory=list)
    total_distance_m: float = 0.0
    total_distance_km: float = 0.0
    objective_value: int = 0
    solve_time_seconds: float = 0.0
    is_optimal: bool = False
    gap_pct: float | None = None


class VRPSolver:
    """Wrap OR-Tools routing solver for capacitated VRP."""

    def __init__(
        self,
        first_solution_strategy: str = "PATH_CHEAPEST_ARC",
        local_search_metaheuristic: str = "GUIDED_LOCAL_SEARCH",
        time_limit_seconds: int = 300,
        enable_logging: bool = False,
    ):
        self.first_solution_strategy = first_solution_strategy
        self.local_search_metaheuristic = local_search_metaheuristic
        self.time_limit_seconds = time_limit_seconds
        self.enable_logging = enable_logging

    def solve(self, instance: VRPInstance) -> VRPSolution:
        """Solve a capacitated VRP instance."""
        start_time = time.time()
        n_nodes = len(instance.station_ids)

        logger.info(
            f"Solving VRP: {instance.num_vehicles} vehicles, "
            f"{n_nodes} nodes, capacity={instance.vehicle_capacity}"
        )

        # Use single depot index
        depot = instance.depot_indices[0]
        manager = pywrapcp.RoutingIndexManager(n_nodes, instance.num_vehicles, depot)
        routing = pywrapcp.RoutingModel(manager)

        # --- Distance callback ---
        # OR-Tools passes "routing indices" that may include depot copies
        # Use IndexToNode to get actual node indices
        dist = instance.distance_matrix

        def distance_callback(i, j):
            return int(dist[manager.IndexToNode(int(i))][manager.IndexToNode(int(j))])

        dist_cb_idx = routing.RegisterTransitCallback(distance_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(dist_cb_idx)

        # Distance dimension
        routing.AddDimension(dist_cb_idx, 0, 300_000, True, "Distance")

        # --- Demand callback (capacity constraint) ---
        # Must use IndexToNode since depot copies have routing indices > n_nodes
        deficits = instance.deficits.tolist() if hasattr(instance.deficits, 'tolist') else list(instance.deficits)

        def demand_callback(idx):
            node = manager.IndexToNode(int(idx))
            return int(deficits[node])

        demand_cb_idx = routing.RegisterUnaryTransitCallback(demand_callback)
        routing.AddDimensionWithVehicleCapacity(
            demand_cb_idx,
            0,
            [instance.vehicle_capacity] * instance.num_vehicles,
            True,
            "Capacity",
        )

        # Allow dropping nodes (penalized)
        node_penalty = 10_000
        for node_idx in range(n_nodes):
            if node_idx != depot:
                routing.AddDisjunction([node_idx], node_penalty)

        # --- Search parameters ---
        search_params = pywrapcp.DefaultRoutingSearchParameters()

        strategy_map = {
            "PATH_CHEAPEST_ARC": routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC,
            "SAVINGS": routing_enums_pb2.FirstSolutionStrategy.SAVINGS,
            "SWEEP": routing_enums_pb2.FirstSolutionStrategy.SWEEP,
            "CHRISTOFIDES": routing_enums_pb2.FirstSolutionStrategy.CHRISTOFIDES,
            "BEST_INSERTION": routing_enums_pb2.FirstSolutionStrategy.BEST_INSERTION,
            "PARALLEL_CHEAPEST_INSERTION": routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION,
        }
        heuristic_map = {
            "GUIDED_LOCAL_SEARCH": routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH,
            "TABU_SEARCH": routing_enums_pb2.LocalSearchMetaheuristic.TABU_SEARCH,
            "SIMULATED_ANNEALING": routing_enums_pb2.LocalSearchMetaheuristic.SIMULATED_ANNEALING,
        }

        search_params.first_solution_strategy = strategy_map.get(self.first_solution_strategy)
        search_params.local_search_metaheuristic = heuristic_map.get(self.local_search_metaheuristic)
        search_params.time_limit.seconds = self.time_limit_seconds
        search_params.log_search = self.enable_logging

        # --- Solve ---
        solution = routing.SolveWithParameters(search_params)
        elapsed = time.time() - start_time

        result = VRPSolution(solve_time_seconds=round(elapsed, 2))

        if not solution:
            logger.warning("No solution found!")
            return result

        # --- Extract routes ---
        total_distance = 0.0
        for vehicle_id in range(instance.num_vehicles):
            index = routing.Start(vehicle_id)
            route, loads = [], []
            route_dist = 0.0

            while not routing.IsEnd(index):
                node = manager.IndexToNode(int(index))
                station_id = instance.station_ids[node]

                load_var = routing.GetDimensionOrDie("Capacity").CumulVar(index)
                load = float(solution.Value(load_var))

                route.append((station_id, load))
                loads.append(load)

                next_idx = solution.Value(routing.NextVar(index))
                if not routing.IsEnd(next_idx):
                    next_node = manager.IndexToNode(int(next_idx))
                    route_dist += dist[node][next_node]
                index = next_idx

            if route:
                end_node = manager.IndexToNode(int(index))
                total_distance += route_dist
                route.append((instance.station_ids[end_node], 0.0))
                result.routes.append(route)
                result.route_loads.append(loads)

        result.total_distance_m = total_distance
        result.total_distance_km = total_distance / 1000.0
        result.objective_value = solution.ObjectiveValue()
        try:
            result.is_optimal = routing.IsOptimal() or solution.IsOptimal()
        except Exception:
            result.is_optimal = False

        if not result.is_optimal:
            try:
                gap = solution.CalcGap()
                result.gap_pct = round(float(gap) * 100, 2)
            except Exception:
                result.gap_pct = None

        n_served = sum(len(r) for r in result.routes)
        logger.info(
            f"VRP solved in {result.solve_time_seconds:.1f}s: "
            f"distance={result.total_distance_km:.1f}km, "
            f"routes={len(result.routes)}, "
            f"stations_served={n_served}, "
            f"optimal={result.is_optimal}"
        )
        return result
