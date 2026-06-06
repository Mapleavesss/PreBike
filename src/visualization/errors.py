"""Prediction error visualization: distribution plots and spatial error maps."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd

from ..utils.logging import setup_logging

logger = setup_logging(__name__)


def plot_error_distribution(
    residuals: np.ndarray,
    figsize: tuple[int, int] = (10, 5),
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Histogram + KDE of prediction errors.

    Args:
        residuals: Model residuals (true - pred).
        figsize: Figure size.
        output_path: Optional save path.

    Returns:
        Matplotlib figure.
    """
    residuals = np.asarray(residuals).ravel()

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Histogram
    ax = axes[0]
    ax.hist(residuals, bins=50, alpha=0.7, color="steelblue", edgecolor="white")
    ax.axvline(np.mean(residuals), color="red", linestyle="--", label=f"Mean={np.mean(residuals):.2f}")
    ax.axvline(0, color="black", linestyle="-", alpha=0.5)
    ax.set_xlabel("Residual (true - pred)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("Error Distribution", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Q-Q plot
    ax = axes[1]
    sorted_residuals = np.sort(residuals)
    theoretical = np.random.normal(
        np.mean(residuals), np.std(residuals), size=len(residuals)
    )
    sorted_theoretical = np.sort(theoretical)
    ax.scatter(sorted_theoretical, sorted_residuals, alpha=0.5, s=10, c="steelblue")
    ax.plot(
        [sorted_theoretical.min(), sorted_theoretical.max()],
        [sorted_theoretical.min(), sorted_theoretical.max()],
        "r--", linewidth=1, label="Identity",
    )
    ax.set_xlabel("Theoretical Quantiles", fontsize=11)
    ax.set_ylabel("Sample Quantiles", fontsize=11)
    ax.set_title("Q-Q Plot", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved error distribution to {output_path}")

    return fig


def plot_spatial_error_map(
    station_gdf: gpd.GeoDataFrame,
    station_errors: np.ndarray,
    error_label: str = "Mean Absolute Error",
    title: str = "Spatial Distribution of Prediction Error",
    figsize: tuple[int, int] = (12, 10),
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Map where each station is colored by its mean absolute error.

    Uses diverging colormap to show overestimation (blue) vs underestimation (red).

    Args:
        station_gdf: GeoDataFrame with station geometries.
        station_errors: Per-station error values (e.g., signed bias).
        error_label: Colorbar label.
        title: Plot title.
        figsize: Figure size.
        output_path: Optional save path.

    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Diverging colormap: blue=overpred, red=underpred
    vmax = max(abs(station_errors.min()), abs(station_errors.max()))
    norm = plt.Normalize(vmin=-vmax, vmax=vmax)

    sc = ax.scatter(
        station_gdf["lng"],
        station_gdf["lat"],
        c=station_errors,
        s=60,
        cmap="RdBu_r",
        norm=norm,
        alpha=0.8,
        edgecolors="black",
        linewidth=0.3,
    )

    cbar = plt.colorbar(sc, ax=ax, shrink=0.7)
    cbar.set_label(error_label, fontsize=11)

    ax.set_xlabel("Longitude", fontsize=11)
    ax.set_ylabel("Latitude", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.set_aspect(1.0 / np.cos(np.mean(station_gdf["lat"]) * np.pi / 180))

    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved spatial error map to {output_path}")

    return fig
