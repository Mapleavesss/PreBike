"""Historical Average baseline: predict = mean of same hour-of-week in training."""

from collections import defaultdict
from typing import Optional
import numpy as np
import pandas as pd

from .base import BaseBaseline
from ...utils.logging import setup_logging

logger = setup_logging(__name__)


class HistoricalAverage(BaseBaseline):
    """Predict demand as the average of the same (station, hour-of-week)
    observed during training.

    This is the simplest possible baseline — any model claiming usefulness
    must beat this by a clear margin.
    """

    def __init__(self):
        super().__init__(name="Historical Average")
        self._lookup: dict[tuple[str, int], float] = {}

    def fit(
        self,
        train_graph: dict,
        val_graph: Optional[dict] = None,
    ) -> "HistoricalAverage":
        """Build (station_id, hour_of_week) → mean_outflow lookup.

        hour_of_week = day_of_week * 24 + hour  (0..167)
        """
        y = self._targets(train_graph)
        ts = train_graph["timestamps"]
        sids = train_graph["station_ids"]
        n_stations = train_graph["n_stations"]

        # Reconstruct station assignment from samples
        n_samples = len(y)
        n_per = n_samples // n_stations if n_stations > 0 else 0
        if n_per == 0:
            logger.warning("Too few samples to reconstruct station mapping")
            self._global_mean = float(np.mean(y))
            return self

        # Group by (station, hour_of_week)
        station_hour_values = defaultdict(list)
        trunc = n_stations * n_per
        for i in range(trunc):
            sid_idx = i // n_per
            if sid_idx < len(sids):
                sid = sids[sid_idx]
                t = pd.Timestamp(ts[i]) if hasattr(ts[i], "hour") else pd.Timestamp(ts[i])
                how = t.dayofweek * 24 + t.hour
                station_hour_values[(sid, how)].append(float(y[i]))

        # Compute mean per group
        self._lookup = {}
        for key, vals in station_hour_values.items():
            self._lookup[key] = np.mean(vals)

        logger.info(
            f"Historical Average fitted: {len(self._lookup)} (station, hour) bins, "
            f"{len(y)} training samples"
        )
        return self

    def predict(self, graph: dict) -> np.ndarray:
        """Look up prediction for each sample by (station, hour-of-week)."""
        y_example = self._targets(graph)
        ts = graph["timestamps"]
        sids = graph["station_ids"]
        n_stations = graph["n_stations"]

        n_samples = len(y_example)
        n_per = n_samples // n_stations if n_stations > 0 else 0

        preds = np.zeros(n_samples)
        if n_per == 0:
            preds[:] = getattr(self, "_global_mean", 0.0)
            return preds

        trunc = n_stations * n_per
        for i in range(trunc):
            sid_idx = i // n_per
            if sid_idx < len(sids):
                sid = sids[sid_idx]
                t = pd.Timestamp(ts[i]) if hasattr(ts[i], "hour") else pd.Timestamp(ts[i])
                how = t.dayofweek * 24 + t.hour
                preds[i] = self._lookup.get((sid, how), 0.0)

        return preds.reshape(-1, 1)
