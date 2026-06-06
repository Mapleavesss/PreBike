"""Station-level demand heatmaps and time series plots."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import geopandas as gpd

from ..utils.logging import setup_logging

logger = setup_logging(__name__)


def plot_station_demand_heatmap(
    station_gdf: gpd.GeoDataFrame,
    values: np.ndarray,
    value_label: str = "Predicted Demand",
    title: str = "Station Demand Heatmap",
    colormap: str = "YlOrRd",
    figsize: tuple[int, int] = (12, 10),
    output_path: str | Path | None = None,
    marker_size_multiplier: float = 100.0,
) -> plt.Figure:
    """Create a spatial scatter plot where station marker size/color encodes demand.

    Args:
        station_gdf: GeoDataFrame with station geometries.
        values: Demand values per station (N,).
        value_label: Label for the colorbar.
        title: Plot title.
        colormap: Matplotlib colormap name.
        figsize: Figure size (width, height).
        output_path: If set, save figure to this path.
        marker_size_multiplier: Scale factor for marker sizes.

    Returns:
        Matplotlib figure.
    """
    if isinstance(values, list):
        values = np.array(values)

    fig, ax = plt.subplots(figsize=figsize)

    # Normalize values for coloring
    vmin, vmax = values.min(), values.max()
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    # Plot stations as scatter
    sc = ax.scatter(
        station_gdf["lng"],
        station_gdf["lat"],
        c=values,
        s=np.clip(values * marker_size_multiplier, 10, 500),
        cmap=colormap,
        norm=norm,
        alpha=0.7,
        edgecolors="black",
        linewidth=0.5,
    )

    # Colorbar
    cbar = plt.colorbar(sc, ax=ax, shrink=0.7)
    cbar.set_label(value_label, fontsize=12)

    # Formatting
    ax.set_xlabel("Longitude", fontsize=11)
    ax.set_ylabel("Latitude", fontsize=11)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Equal aspect for map-like display
    ax.set_aspect(1.0 / np.cos(np.mean(station_gdf["lat"]) * np.pi / 180))

    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved heatmap to {output_path}")

    return fig


def plot_demand_timeseries(
    timestamps: pd.DatetimeIndex,
    true_demand: np.ndarray,
    predicted_demand: np.ndarray,
    station_id: str = "",
    figsize: tuple[int, int] = (14, 5),
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Compare true vs predicted demand for a single station over time.

    Args:
        timestamps: Time axis.
        true_demand: Ground truth values.
        predicted_demand: Predicted values.
        station_id: Station identifier (for title).
        figsize: Figure size.
        output_path: Optional save path.

    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(timestamps, true_demand, label="True demand", color="black", alpha=0.8, linewidth=1)
    ax.plot(timestamps, predicted_demand, label="Predicted demand", color="red", alpha=0.8, linewidth=1, linestyle="--")

    # Residuals
    residuals = np.array(true_demand) - np.array(predicted_demand)
    ax.fill_between(
        timestamps,
        0, residuals,
        alpha=0.2,
        color="gray",
        label=f"Residual (MAE={np.mean(np.abs(residuals)):.2f})",
    )

    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Hourly Demand", fontsize=11)
    title = f"Station {station_id}" if station_id else "Station Demand Time Series"
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def plot_weekly_pattern(
    hourly_df: pd.DataFrame,
    station_ids: list[str] | None = None,
    figsize: tuple[int, int] = (12, 6),
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Plot average weekly demand pattern across stations.

    Args:
        hourly_df: DataFrame with 'hour', 'dow', 'out_flow' columns.
        station_ids: Optional subset of stations to include.
        figsize: Figure size.

    Returns:
        Matplotlib figure.
    """
    df = hourly_df.copy()
    if station_ids:
        df = df[df["station_id"].isin(station_ids)]

    # Average demand by (dow, hour)
    pattern = df.groupby(["dow", "hour"])["out_flow"].mean().unstack(level=0)

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(pattern.T, aspect="auto", cmap="YlOrRd", interpolation="nearest")

    ax.set_xlabel("Hour of Day", fontsize=11)
    ax.set_ylabel("Day of Week (0=Mon)", fontsize=11)
    ax.set_title("Average Hourly Demand by Day of Week", fontsize=13, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Avg out-flow", fontsize=10)

    ax.set_xticks(range(24))
    ax.set_yticks(range(7))
    ax.set_yticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])

    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig
