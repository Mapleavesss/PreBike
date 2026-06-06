"""Spatial autocorrelation metrics: Moran's I and LISA for residuals.

These metrics validate whether the ST-GNN has successfully captured
spatial dependency — ideally, residuals should show no significant
spatial autocorrelation (Moran's I ≈ 0, p > 0.05).
"""

import numpy as np
import libpysal

from ..utils.logging import setup_logging

logger = setup_logging(__name__)


def compute_morans_i(
    residuals: np.ndarray,
    weights: libpysal.weights.W,
    permutations: int = 999,
) -> dict:
    """Compute Global Moran's I statistic and p-value for residual spatial autocorrelation.

    H0: residuals are randomly distributed in space (no spatial autocorrelation).
    Reject H0 (p < 0.05) → residuals still have spatial structure → model
    didn't fully capture spatial dependency.

    Args:
        residuals: Model residuals per station (N,).
        weights: PySAL spatial weights object (W) from KNNWeightMatrix.
        permutations: Number of random permutations for p-value estimation.

    Returns:
        Dict with 'morans_i', 'p_value', 'expected_i', 'z_score'.
    """
    try:
        from esda.moran import Moran  # type: ignore
    except ImportError:
        logger.error("esda not installed. Install with: pip install esda")
        raise

    # Ensure weights are row-standardized
    w = weights
    w.transform = "r"

    mi = Moran(residuals, w, permutations=permutations)

    result = {
        "morans_i": round(mi.I, 4),
        "p_value": round(mi.p_sim, 4),
        "expected_i": round(mi.EI, 4),
        "z_score": round(mi.z_sim, 4),
        "significant": mi.p_sim < 0.05,
        "permutations": permutations,
    }

    logger.info(
        f"Moran's I = {result['morans_i']} (p={result['p_value']}, "
        f"z={result['z_score']}) — "
        f"{'significant' if result['significant'] else 'not significant'} "
        f"spatial autocorrelation"
    )
    return result


def compute_lisa(
    residuals: np.ndarray,
    weights: libpysal.weights.W,
    permutations: int = 999,
) -> dict:
    """Compute Local Indicators of Spatial Association (LISA) for each station.

    Identifies clusters:
        - HH (High-High): high residual surrounded by high residual
        - LL (Low-Low): low residual surrounded by low residual
        - HL (High-Low): high residual surrounded by low residual (outlier)
        - LH (Low-High): low residual surrounded by high residual (outlier)

    Args:
        residuals: Model residuals per station (N,).
        weights: PySAL spatial weights object.
        permutations: Number of permutations for significance testing.

    Returns:
        Dict with 'local_i' (array), 'p_values' (array), 'q_codes' (array 1-4),
        'cluster_map' (list of labels).
    """
    try:
        from esda.moran import Moran_Local  # type: ignore
    except ImportError:
        logger.error("esda not installed.")
        raise

    w = weights
    w.transform = "r"

    lisa = Moran_Local(residuals, w, permutations=permutations)

    # Quadrant codes: 1=HH, 2=LH, 3=LL, 4=HL
    cluster_labels = {
        1: "HH", 2: "LH", 3: "LL", 4: "HL",
    }
    clusters = [
        cluster_labels.get(q, "NS")  # Not significant
        for q in lisa.q
    ]

    result = {
        "local_i": lisa.Is,
        "p_values": lisa.p_sim,
        "q_codes": lisa.q,
        "cluster_map": clusters,
        "significance_mask": lisa.p_sim < 0.05,
        "n_significant": int((lisa.p_sim < 0.05).sum()),
    }

    logger.info(
        f"LISA: {result['n_significant']}/{len(residuals)} "
        f"stations have significant local spatial autocorrelation"
    )
    return result
