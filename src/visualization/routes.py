"""VRP route visualization using Kepler.gl and Matplotlib."""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import Point, LineString

from ..optimization.solver import VRPSolution
from ..utils.logging import setup_logging

logger = setup_logging(__name__)


def build_routes_geodataframe(
    solution: VRPSolution,
    station_ids: list[str],
    station_gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Build a GeoDataFrame of vehicle routes with per-vehicle columns.

    Args:
        solution: VRPSolution from solver.
        station_ids: Full station ID list (from VRPInstance).
        station_gdf: GeoDataFrame with station geometries.

    Returns:
        GeoDataFrame with LineString geometry per route segment.
    """
    route_segments = []

    # Build station lookup
    station_geom = dict(zip(station_gdf["station_id"], station_gdf.geometry))

    for vehicle_id, route in enumerate(solution.routes):
        for i in range(len(route) - 1):
            sid_i = route[i][0]
            sid_j = route[i + 1][0]

            geom_i = station_geom.get(sid_i)
            geom_j = station_geom.get(sid_j)

            if geom_i is not None and geom_j is not None:
                line = LineString([geom_i, geom_j])
                route_segments.append({
                    "vehicle_id": vehicle_id,
                    "from_station": sid_i,
                    "to_station": sid_j,
                    "load_from": route[i][1],
                    "geometry": line,
                })

    return gpd.GeoDataFrame(route_segments, crs=station_gdf.crs)


def plot_vrp_routes_matplotlib(
    solution: VRPSolution,
    deficits: np.ndarray,
    station_gdf: gpd.GeoDataFrame,
    depot_ids: list[str],
    figsize: tuple[int, int] = (14, 10),
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Plot VRP routes on a Matplotlib map.

    Args:
        solution: VRPSolution with computed routes.
        deficits: Surplus/deficit per station.
        station_gdf: GeoDataFrame with station geometries.
        depot_ids: List of depot station IDs.
        figsize: Figure size.
        output_path: Optional save path.

    Returns:
        Matplotlib figure.
    """
    # Color palette for vehicles
    colors = plt.cm.Set1(np.linspace(0, 1, max(len(solution.routes), 1)))

    fig, ax = plt.subplots(figsize=figsize)

    # Plot all stations as background (size = |deficit|, color = sign)
    deficit_values = np.array(deficits)
    norm_deficit = max(abs(deficit_values.min()), abs(deficit_values.max()), 1)

    for i, (_, row) in enumerate(station_gdf.iterrows()):
        sid = str(row["station_id"])
        if sid in depot_ids:
            # Depots as stars
            ax.scatter(
                row["lng"], row["lat"],
                marker="*", s=300, c="gold",
                edgecolors="black", linewidth=1.5,
                zorder=5, label="Depot" if i == 0 else "",
            )
        elif i < len(deficit_values) and abs(deficit_values[i]) > 0:
            # Active stations
            color = "red" if deficit_values[i] > 0 else "blue"
            size = min(abs(deficit_values[i]) * 30, 300)
            ax.scatter(
                row["lng"], row["lat"],
                marker="o", s=size, c=color,
                alpha=0.6, edgecolors="black", linewidth=0.5,
                zorder=3,
            )
        else:
            # Inactive stations (small gray dots)
            ax.scatter(
                row["lng"], row["lat"],
                marker=".", s=10, c="gray", alpha=0.3, zorder=1,
            )

    # Plot routes
    for v_id, route in enumerate(solution.routes):
        route_coords = []
        for sid, _ in route:
            row = station_gdf[station_gdf["station_id"] == sid]
            if not row.empty:
                route_coords.append((row.iloc[0]["lng"], row.iloc[0]["lat"]))

        if len(route_coords) > 1:
            route_line = np.array(route_coords)
            ax.plot(
                route_line[:, 0], route_line[:, 1],
                color=colors[v_id], linewidth=2, alpha=0.7,
                zorder=4,
                label=f"Vehicle {v_id + 1}",
            )
            # Arrows at midpoints
            for i in range(len(route_coords) - 1):
                mid = (np.array(route_coords[i]) + np.array(route_coords[i + 1])) / 2
                dx = route_coords[i + 1][0] - route_coords[i][0]
                dy = route_coords[i + 1][1] - route_coords[i][1]
                ax.annotate(
                    "", xy=route_coords[i + 1], xytext=route_coords[i],
                    arrowprops=dict(
                        arrowstyle="->", color=colors[v_id],
                        lw=1, alpha=0.5,
                    ),
                )

    ax.set_xlabel("Longitude", fontsize=11)
    ax.set_ylabel("Latitude", fontsize=11)
    ax.set_title("VRP Rebalancing Routes", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_aspect(1.0 / np.cos(np.mean(station_gdf["lat"]) * np.pi / 180))

    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved VRP route map to {output_path}")

    return fig


def plot_vrp_routes_kepler(
    solution: VRPSolution,
    deficits: np.ndarray,
    station_gdf: gpd.GeoDataFrame,
    depot_ids: list[str],
    output_path: str | Path | None = None,
) -> None:
    """Create an interactive Kepler.gl HTML map of VRP routes.

    Requires keplergl package. Saves an HTML file.

    Args:
        solution: VRPSolution with computed routes.
        deficits: Surplus/deficit per station.
        station_gdf: GeoDataFrame with station geometries.
        depot_ids: Depot station IDs.
        output_path: Output HTML path (default: outputs/figures/vrp_routes.html).
    """
    try:
        from keplergl import KeplerGl  # type: ignore
    except ImportError:
        logger.error("keplergl not installed. Install with: pip install keplergl")
        raise

    # Prepare station data with deficit info
    station_data = station_gdf.copy()
    station_data["deficit"] = 0.0
    station_data["is_depot"] = station_data["station_id"].isin(depot_ids).astype(int)
    for i, sid in enumerate(station_gdf["station_id"]):
        if i < len(deficits):
            station_data.loc[
                station_data["station_id"] == sid, "deficit"
            ] = deficits[i]

    # Prepare route data
    routes_gdf = build_routes_geodataframe(solution, [], station_gdf)

    # Kepler.gl config
    config = {
        "version": "v1",
        "config": {
            "visState": {
                "layers": [
                    {
                        "id": "stations",
                        "type": "point",
                        "config": {
                            "dataId": "stations",
                            "label": "Stations",
                            "columns": {"lat": "lat", "lng": "lng"},
                            "color": [255, 200, 50],
                            "radius": 100,
                        },
                    },
                    {
                        "id": "routes",
                        "type": "line",
                        "config": {
                            "dataId": "routes",
                            "label": "Routes",
                            "color": [50, 150, 255],
                        },
                    },
                ],
            },
        },
    }

    kepler_map = KeplerGl(height=800, config=config)
    kepler_map.add_data(data=station_data, name="stations")
    kepler_map.add_data(data=routes_gdf, name="routes")

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        kepler_map.save_to_html(file_name=str(output_path))
        logger.info(f"Saved Kepler.gl map to {output_path}")

    return kepler_map
