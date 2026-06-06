"""Combined dashboard: aggregate all visualizations into a single figure."""

from pathlib import Path

import matplotlib.pyplot as plt
import geopandas as gpd

from ..optimization.solver import VRPSolution
from ..utils.logging import setup_logging

from .heatmaps import plot_station_demand_heatmap
from .errors import plot_error_distribution, plot_spatial_error_map
from .routes import plot_vrp_routes_matplotlib

logger = setup_logging(__name__)


def create_dashboard(
    station_gdf: gpd.GeoDataFrame,
    predictions: list | None = None,
    targets: list | None = None,
    errors: list | None = None,
    solution: VRPSolution | None = None,
    deficits: list | None = None,
    depot_ids: list | None = None,
    figsize: tuple = (16, 12),
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Create a 2×2 dashboard combining predictions, errors, and VRP routes.

    Args:
        station_gdf: Station GeoDataFrame.
        predictions: Predicted demand per station (optional).
        targets: True demand per station (optional).
        errors: Error values per station (optional).
        solution: VRPSolution (optional).
        deficits: Deficit values (optional).
        depot_ids: Depot station IDs (optional).
        figsize: Figure size.
        output_path: Optional save path.

    Returns:
        Matplotlib figure with subplots.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # Upper-left: Predicted demand heatmap
    if predictions is not None:
        ax = axes[0, 0]
        values = predictions if isinstance(predictions, list) else predictions
        sc = ax.scatter(
            station_gdf["lng"], station_gdf["lat"],
            c=values, s=40, cmap="YlOrRd", alpha=0.7,
        )
        plt.colorbar(sc, ax=ax, shrink=0.6)
        ax.set_title("Predicted Demand", fontsize=12, fontweight="bold")
        ax.set_aspect(1.0 / gpd.datasets.utils.get_projection(station_gdf.crs))

    # Upper-right: True demand heatmap
    if targets is not None:
        ax = axes[0, 1]
        values = targets if isinstance(targets, list) else targets
        sc = ax.scatter(
            station_gdf["lng"], station_gdf["lat"],
            c=values, s=40, cmap="YlOrRd", alpha=0.7,
        )
        plt.colorbar(sc, ax=ax, shrink=0.6)
        ax.set_title("True Demand", fontsize=12, fontweight="bold")
        ax.set_aspect(1.0 / gpd.datasets.utils.get_projection(station_gdf.crs))

    # Lower-left: Error map
    if errors is not None:
        ax = axes[1, 0]
        values = errors if isinstance(errors, list) else errors
        vmax = max(abs(min(values)), abs(max(values)))
        sc = ax.scatter(
            station_gdf["lng"], station_gdf["lat"],
            c=values, s=40, cmap="RdBu_r",
            vmin=-vmax, vmax=vmax, alpha=0.7,
        )
        plt.colorbar(sc, ax=ax, shrink=0.6)
        ax.set_title("Prediction Error (bias)", fontsize=12, fontweight="bold")
        ax.set_aspect(1.0 / gpd.datasets.utils.get_projection(station_gdf.crs))

    # Lower-right: VRP route map
    if solution is not None and deficits is not None and depot_ids is not None:
        ax = axes[1, 1]
        # Simple route visualization in dashboard
        colors = plt.cm.Set1(np.linspace(0, 1, len(solution.routes)))
        for v_id, route in enumerate(solution.routes):
            coords = []
            for sid, _ in route:
                row = station_gdf[station_gdf["station_id"] == sid]
                if not row.empty:
                    coords.append((row.iloc[0]["lng"], row.iloc[0]["lat"]))
            if coords:
                route_arr = np.array(coords)
                ax.plot(route_arr[:, 0], route_arr[:, 1], color=colors[v_id], linewidth=2, alpha=0.7)

        # Depots
        for sid in depot_ids:
            row = station_gdf[station_gdf["station_id"] == sid]
            if not row.empty:
                ax.scatter(
                    row.iloc[0]["lng"], row.iloc[0]["lat"],
                    marker="*", s=200, c="gold", edgecolors="black",
                )

        ax.set_title("VRP Rebalancing Routes", fontsize=12, fontweight="bold")
        ax.set_aspect(1.0 / gpd.datasets.utils.get_projection(station_gdf.crs))

    for ax in axes.ravel():
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved dashboard to {output_path}")

    return fig
