"""XGBoost baseline: tree-based regression with lag features."""

from typing import Optional
import numpy as np

from .base import BaseBaseline
from ...utils.logging import setup_logging

logger = setup_logging(__name__)


class XGBoostBaseline(BaseBaseline):
    """XGBoost regression using the same temporal features as ST-GNN.

    Treats each sample independently (no spatial structure), uses all
    T_in steps flattened as input features. This isolates the value
    of spatial/temporal graph structure vs. a strong non-linear tabular model.

    If xgboost is not installed, falls back to sklearn RandomForest.
    """

    def __init__(self, n_estimators: int = 200, max_depth: int = 6, use_rf_fallback: bool = True):
        """
        Args:
            n_estimators: Number of trees.
            max_depth: Max tree depth.
            use_rf_fallback: Use RandomForest if xgboost not installed.
        """
        super().__init__(name="XGBoost" if not use_rf_fallback else "GradientBoosted")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.use_rf_fallback = use_rf_fallback
        self._model = None

    def _build_xy(self, graph: dict) -> tuple[np.ndarray, np.ndarray]:
        """Extract features (flattened) and targets from graph dict.

        Features: take all T_in time steps, flatten to (N, T_in * F).
        """
        X = self._flatten_features(graph)
        y = self._targets(graph)
        return X, y

    def fit(
        self,
        train_graph: dict,
        val_graph: Optional[dict] = None,
    ) -> "XGBoostBaseline":
        """Train XGBoost/GBRT on flattened graph features."""
        X_train, y_train = self._build_xy(train_graph)
        logger.info(f"XGBoost training: X={X_train.shape}, y={y_train.shape}")
        logger.info(f"  Features: {train_graph.get('feature_cols', 'auto')} × T_in={train_graph.get('T_in', 12)}")

        try:
            import xgboost as xgb
            self._model = xgb.XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=0.1,
                verbosity=0,
                n_jobs=-1,
                random_state=42,
            )
            self._model.fit(X_train, y_train)
            model_name = "XGBoost"
        except ImportError:
            if self.use_rf_fallback:
                from sklearn.ensemble import GradientBoostingRegressor
                logger.info("xgboost not installed, using GradientBoostingRegressor instead")
                self._model = GradientBoostingRegressor(
                    n_estimators=min(self.n_estimators, 100),
                    max_depth=self.max_depth,
                    random_state=42,
                )
                self._model.fit(X_train, y_train)
                model_name = "GBRT"
            else:
                raise

        logger.info(f"{model_name} trained: {len(y_train)} samples")
        return self

    def predict(self, graph: dict) -> np.ndarray:
        """Predict using trained model."""
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        X, _ = self._build_xy(graph)
        preds = self._model.predict(X)
        return preds.reshape(-1, 1)
