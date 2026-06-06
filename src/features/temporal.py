"""Temporal feature encoding: cyclical time, lag features, rush hour flags."""

import numpy as np
import pandas as pd

from ..utils.logging import setup_logging

logger = setup_logging(__name__)


class TemporalFeatureEncoder:
    """Encode time metadata into cyclical and binary features for model input."""

    @staticmethod
    def encode(df: pd.DataFrame) -> pd.DataFrame:
        """Add temporal features derived from the 'timestamp' column.

        Adds columns:
            hour_sin, hour_cos     — cyclical 24-hour encoding
            dow_sin, dow_cos       — cyclical day-of-week encoding (0=Monday)
            is_weekend             — binary (Sat/Sun = 1)
            is_rush_hour           — binary (7-9am or 4-7pm on weekdays)

        Args:
            df: DataFrame with 'timestamp' column.

        Returns:
            DataFrame with added feature columns.
        """
        df = df.copy()

        if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        hour = df["timestamp"].dt.hour
        dow = df["timestamp"].dt.dayofweek  # 0=Mon, 6=Sun

        # Cyclical hour encoding
        hour_rad = 2 * np.pi * hour / 24
        df["hour_sin"] = np.sin(hour_rad)
        df["hour_cos"] = np.cos(hour_rad)

        # Cyclical day-of-week encoding
        dow_rad = 2 * np.pi * dow / 7
        df["dow_sin"] = np.sin(dow_rad)
        df["dow_cos"] = np.cos(dow_rad)

        # Weekend flag
        df["is_weekend"] = (dow >= 5).astype(int)

        # Rush hour flag (weekdays: 7-9am, 4-7pm)
        is_weekday = dow < 5
        morning_rush = (hour >= 7) & (hour <= 9)
        evening_rush = (hour >= 16) & (hour <= 19)
        df["is_rush_hour"] = (is_weekday & (morning_rush | evening_rush)).astype(int)

        logger.info(f"Added temporal features: hour_sin/cos, dow_sin/cos, is_weekend, is_rush_hour")
        return df

    @staticmethod
    def build_lag_features(
        df: pd.DataFrame,
        lags: list[int],
        station_col: str = "station_id",
        time_col: str = "timestamp",
        value_col: str = "out_flow",
    ) -> pd.DataFrame:
        """Create lagged demand features for each station's time series.

        For each station independently, creates shifted copies of value_col
        at each lag value. Missing lag values (at the start of the series)
        are filled with 0.

        Args:
            df: DataFrame with station_id, timestamp, and a value column.
            lags: List of lag values, e.g. [1, 2, 3, 24, 168] for 1h, 2h, ...
            station_col: Column name for station ID.
            time_col: Column name for timestamp.
            value_col: Column name for the demand value to lag.

        Returns:
            DataFrame with additional lag columns.
        """
        df = df.copy()
        df = df.sort_values([station_col, time_col])

        for lag in lags:
            col_name = f"demand_lag_{lag}h"
            df[col_name] = (
                df.groupby(station_col)[value_col]
                .shift(lag)
                .fillna(0)
                .astype(df[value_col].dtype)
            )

        logger.info(f"Built lag features: {lags}")
        return df

    @staticmethod
    def build_static_features(
        station_meta: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build static station-level features.

        Args:
            station_meta: DataFrame with station_id, lat, lng, and optional
                          'capacity' column.

        Returns:
            DataFrame with engineered static features: lat_norm, lng_norm,
            in_degree (placeholder for graph features later).
        """
        df = station_meta.copy()

        # Normalize coordinates
        df["lat_norm"] = (df["lat"] - df["lat"].mean()) / df["lat"].std()
        df["lng_norm"] = (df["lng"] - df["lng"].mean()) / df["lng"].std()

        # Initialize capacity to 0 if not present
        if "capacity" not in df.columns:
            df["capacity"] = 0

        logger.info(f"Built static features for {len(df)} stations")
        return df
