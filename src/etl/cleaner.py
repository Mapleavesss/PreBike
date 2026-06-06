"""Trip data cleaning: null filtering, coordinate checks, short-trip removal."""

import pandas as pd

from ..utils.logging import setup_logging

logger = setup_logging(__name__)


class TripCleaner:
    """Remove invalid or suspicious trip records."""

    @staticmethod
    def drop_null_stations(df: pd.DataFrame) -> pd.DataFrame:
        """Remove rows where start_station_id is null/empty."""
        n_before = len(df)
        df = df[df["start_station_id"].notna() & (df["start_station_id"] != "")].copy()
        n_after = len(df)
        if n_before > n_after:
            logger.info(f"Dropped {n_before - n_after} rows with null start station")
        return df

    @staticmethod
    def drop_zero_coords(df: pd.DataFrame) -> pd.DataFrame:
        """Remove rows where lat/lng are zero (default values)."""
        n_before = len(df)
        df = df[
            (df["start_lat"] != 0.0)
            & (df["start_lng"] != 0.0)
        ].copy()
        n_after = len(df)
        if n_before > n_after:
            logger.info(f"Dropped {n_before - n_after} rows with zero coordinates")
        return df

    @staticmethod
    def remove_short_trips(
        df: pd.DataFrame,
        min_seconds: int = 60,
    ) -> pd.DataFrame:
        """Remove trips shorter than min_seconds (likely rebalancing moves or errors).

        Args:
            df: Trip DataFrame with 'started_at' and 'ended_at' columns.
            min_seconds: Minimum trip duration in seconds.
        """
        n_before = len(df)

        if "duration_sec" not in df.columns:
            duration = (df["ended_at"] - df["started_at"]).dt.total_seconds()
            df = df[duration >= min_seconds].copy()
        else:
            df = df[df["duration_sec"] >= min_seconds].copy()

        n_after = len(df)
        if n_before > n_after:
            logger.info(f"Dropped {n_before - n_after} trips shorter than {min_seconds}s")
        return df

    @staticmethod
    def remove_outside_bbox(
        df: pd.DataFrame,
        lat_range: tuple[float, float] = (40.6, 40.9),
        lng_range: tuple[float, float] = (-74.2, -73.9),
    ) -> pd.DataFrame:
        """Remove trips with start coordinates outside a bounding box.

        Default bounding box roughly covers NYC + Jersey City area.
        """
        n_before = len(df)
        df = df[
            df["start_lat"].between(*lat_range)
            & df["start_lng"].between(*lng_range)
        ].copy()
        n_after = len(df)
        if n_before > n_after:
            logger.info(f"Dropped {n_before - n_after} trips outside bounding box")
        return df
