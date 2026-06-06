"""ARIMA baseline: per-station ARIMA(p,d,q) using statsmodels."""

from typing import Optional
import numpy as np

from .base import BaseBaseline
from ...utils.logging import setup_logging

logger = setup_logging(__name__)


class ARIMABaseline(BaseBaseline):
    """Fit an ARIMA model per station.

    For each station: extracts training time series → fits ARIMA → forecasts.
    Since the graph data uses sliding windows (T_in=12, T_out=1), we rebuild
    each station's full training series, fit ARIMA, then forecast the test
    period length.

    Performance: with 184 stations × (1,0,1), ~5-10 min total.
    Higher order (3,1,2) → ~1-2 hours.
    """

    def __init__(self, order: tuple[int, int, int] = (1, 0, 1)):
        super().__init__(name=f"ARIMA{order}")
        self.order = order
        self._fitted_models: dict[str, object] = {}

    def _extract_series(self, graph: dict) -> dict[str, np.ndarray]:
        """Rebuild per-station time series from sliding window targets.

        Since graph data is ordered (station sorted, time sorted),
        and each station has n_per = N // n_stations samples,
        we extract each station's contiguous target series.
        """
        y = self._targets(graph)
        sids = graph["station_ids"]
        n_stations = graph["n_stations"]
        n_samples = len(y)
        n_per = n_samples // n_stations if n_stations > 0 else 0

        if n_per == 0:
            return {}

        series = {}
        trunc = n_stations * n_per
        for i, sid in enumerate(sids):
            if i >= n_stations:
                break
            start = i * n_per
            end = start + n_per if start + n_per <= trunc else trunc
            series[sid] = y[start:end].copy()
        return series

    def fit(
        self,
        train_graph: dict,
        val_graph: Optional[dict] = None,
    ) -> "ARIMABaseline":
        """Fit ARIMA to each station's time series."""
        from statsmodels.tsa.arima.model import ARIMA

        series = self._extract_series(train_graph)
        if not series:
            logger.warning("No time series extracted from training graph")
            return self

        logger.info(f"Fitting ARIMA{self.order} for {len(series)} stations...")
        for sid, y_series in series.items():
            try:
                model = ARIMA(y_series, order=self.order)
                fitted = model.fit(method_kwargs={"maxiter": 100}, disp=0)
                self._fitted_models[sid] = fitted
            except Exception as e:
                logger.warning(f"  Station {sid}: ARIMA failed ({e})")
                self._fitted_models[sid] = None

        n_ok = sum(1 for v in self._fitted_models.values() if v is not None)
        logger.info(f"ARIMA fit complete: {n_ok}/{len(series)} stations OK")
        return self

    def predict(self, graph: dict) -> np.ndarray:
        """Forecast each station's full test period with fitted ARIMA."""
        y = self._targets(graph)
        sids = graph["station_ids"]
        n_stations = graph["n_stations"]
        n_samples = len(y)
        n_per = n_samples // n_stations if n_stations > 0 else 0

        preds = np.full(n_samples, np.nan)

        if n_per == 0:
            return preds.reshape(-1, 1)

        for i, sid in enumerate(sids):
            start = i * n_per
            end = start + n_per

            fitted = self._fitted_models.get(sid)
            if fitted is not None:
                try:
                    forecast = fitted.forecast(steps=n_per)
                    preds[start:start + len(forecast)] = forecast
                except Exception as e:
                    logger.warning(f"  Station {sid}: forecast failed ({e})")
                    preds[start:end] = 0.0
            else:
                preds[start:end] = 0.0

        # Safety fill
        preds = np.nan_to_num(preds, nan=0.0)
        return preds.reshape(-1, 1)
