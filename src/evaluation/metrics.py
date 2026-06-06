"""Prediction evaluation metrics."""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class PredictionMetrics:
    """Container for all prediction evaluation metrics."""
    rmse: float = 0.0
    mae: float = 0.0
    smape: float = 0.0
    r2: float = 0.0
    explained_variance: float = 0.0
    mape: float = 0.0
    n_samples: int = 0

    def to_dict(self) -> dict:
        return {k: round(v, 4) for k, v in self.__dict__.items()}


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> PredictionMetrics:
    """Compute comprehensive prediction metrics.

    Args:
        y_true: Ground truth values.
        y_pred: Predicted values.

    Returns:
        PredictionMetrics with all computed values.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    n = len(y_true)
    if n == 0:
        return PredictionMetrics()

    errors = y_true - y_pred
    abs_errors = np.abs(errors)

    # RMSE
    rmse = np.sqrt(np.mean(errors ** 2))

    # MAE
    mae = np.mean(abs_errors)

    # MAPE (avoid division by zero)
    nonzero_mask = y_true != 0
    if nonzero_mask.sum() > 0:
        mape = np.mean(np.abs(errors[nonzero_mask] / y_true[nonzero_mask])) * 100
    else:
        mape = 0.0

    # SMAPE
    denominator = (np.abs(y_true) + np.abs(y_pred))
    denom_mask = denominator > 0
    if denom_mask.sum() > 0:
        smape = 2.0 * np.mean(np.abs(errors[denom_mask]) / denominator[denom_mask]) * 100
    else:
        smape = 0.0

    # R²
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + 1e-10))

    # Explained variance
    ev = 1 - (np.var(errors) / (np.var(y_true) + 1e-10))

    return PredictionMetrics(
        rmse=rmse,
        mae=mae,
        mape=mape,
        smape=smape,
        r2=r2,
        explained_variance=ev,
        n_samples=n,
    )


def compute_station_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    station_ids: list[str],
) -> dict[str, PredictionMetrics]:
    """Compute per-station prediction metrics.

    Args:
        y_true: (N, T) ground truth.
        y_pred: (N, T) predictions.
        station_ids: List of station IDs.

    Returns:
        Dict mapping station_id -> PredictionMetrics.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    results = {}
    for i, sid in enumerate(station_ids):
        results[str(sid)] = compute_all_metrics(y_true[i], y_pred[i])

    return results
