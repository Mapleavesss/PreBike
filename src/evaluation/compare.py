"""Baseline model comparison framework."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..utils.logging import setup_logging

logger = setup_logging(__name__)


@dataclass
class ComparisonResult:
    """Container for baseline vs ST-GNN comparison results."""
    model_name: str
    metrics: dict[str, float]
    train_time_s: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)


class BaselineComparator:
    """Train and evaluate all baseline models, produce comparison table."""

    def __init__(self):
        self.results: list[ComparisonResult] = []

    def add_result(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        train_time_s: float = 0.0,
        params: dict | None = None,
    ) -> ComparisonResult:
        """Compute metrics and add to comparison.

        Args:
            model_name: Name of the model.
            y_true: Ground truth values.
            y_pred: Predicted values.
            train_time_s: Training time in seconds.
            params: Model hyperparameters.

        Returns:
            ComparisonResult with computed metrics.
        """
        from .metrics import compute_all_metrics
        metrics = compute_all_metrics(y_true, y_pred)

        result = ComparisonResult(
            model_name=model_name,
            metrics=metrics.to_dict(),
            train_time_s=train_time_s,
            params=params or {},
        )
        self.results.append(result)
        logger.info(f"Baseline {model_name}: RMSE={metrics.rmse:.4f}, MAE={metrics.mae:.4f}")
        return result

    def to_dataframe(self) -> pd.DataFrame:
        """Produce a comparison table as DataFrame.

        Returns:
            DataFrame with rows=model, columns=metric.
        """
        rows = []
        for r in self.results:
            row = {"model": r.model_name, **r.metrics, "train_time_s": r.train_time_s}
            rows.append(row)
        return pd.DataFrame(rows).set_index("model")

    def rank_models(self, metric: str = "rmse") -> pd.DataFrame:
        """Rank models by a given metric (lower RMSE = better).

        Args:
            metric: Metric name to rank by.

        Returns:
            Sorted DataFrame with rank column.
        """
        df = self.to_dataframe()
        ascending = metric in ("rmse", "mae", "mape", "smape")
        df = df.sort_values(metric, ascending=ascending)
        df["rank"] = range(1, len(df) + 1)
        return df
