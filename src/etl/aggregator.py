"""Trip-to-hourly-demand aggregation and net flow computation."""

import pandas as pd

from ..utils.logging import setup_logging

logger = setup_logging(__name__)


class HourlyAggregator:
    """Aggregate cleaned trips into hourly station-level demand."""

    def aggregate(
        self,
        df: pd.DataFrame,
        freq: str = "1h",
    ) -> pd.DataFrame:
        """Aggregate trips into hourly out-flow / in-flow per station.

        Args:
            df: Cleaned trip DataFrame with 'start_station_id', 'end_station_id',
                'started_at', 'ended_at' columns.
            freq: Pandas offset alias for aggregation (default '1h').

        Returns:
            DataFrame with columns:
                station_id, timestamp, hour, dow, out_flow, in_flow, net_flow
        """
        # Departures (out-flow): group by start station + rounded start time
        df_out = (
            df.groupby([
                "start_station_id",
                pd.Grouper(key="started_at", freq=freq),
            ])
            .size()
            .reset_index(name="out_flow")
            .rename(columns={"start_station_id": "station_id", "started_at": "timestamp"})
        )

        # Arrivals (in-flow): group by end station + rounded end time
        df_in = (
            df.groupby([
                "end_station_id",
                pd.Grouper(key="ended_at", freq=freq),
            ])
            .size()
            .reset_index(name="in_flow")
            .rename(columns={"end_station_id": "station_id", "ended_at": "timestamp"})
        )

        # Full outer join on (station_id, timestamp)
        hourly = pd.merge(df_out, df_in, on=["station_id", "timestamp"], how="outer")
        hourly = hourly.fillna(0)
        hourly["out_flow"] = hourly["out_flow"].astype(int)
        hourly["in_flow"] = hourly["in_flow"].astype(int)
        hourly["net_flow"] = hourly["out_flow"] - hourly["in_flow"]

        # Temporal metadata
        hourly["timestamp"] = pd.to_datetime(hourly["timestamp"], utc=True)
        hourly["hour"] = hourly["timestamp"].dt.hour
        hourly["dow"] = hourly["timestamp"].dt.dayofweek  # 0=Monday

        hourly = hourly.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

        logger.info(
            f"Hourly aggregation: {len(hourly):,} rows, "
            f"{hourly['station_id'].nunique()} stations, "
            f"time range: {hourly['timestamp'].min()} to {hourly['timestamp'].max()}"
        )
        return hourly

    @staticmethod
    def extract_station_metadata(df: pd.DataFrame) -> pd.DataFrame:
        """Extract unique station metadata (ID, name, lat, lng) from trip data.

        Args:
            df: Raw trip DataFrame.

        Returns:
            DataFrame with columns: station_id, station_name, lat, lng.
            One row per unique station, with coordinates averaged if multiple.
        """
        start = df[["start_station_id", "start_station_name", "start_lat", "start_lng"]].dropna(
            subset=["start_station_id"]
        )
        start = start.rename(columns={
            "start_station_id": "station_id",
            "start_station_name": "station_name",
            "start_lat": "lat",
            "start_lng": "lng",
        })

        end = df[["end_station_id", "end_station_name", "end_lat", "end_lng"]].dropna(
            subset=["end_station_id"]
        )
        end = end.rename(columns={
            "end_station_id": "station_id",
            "end_station_name": "station_name",
            "end_lat": "lat",
            "end_lng": "lng",
        })

        meta = pd.concat([start, end], ignore_index=True)
        meta = meta.groupby("station_id").agg({
            "station_name": "first",
            "lat": "mean",
            "lng": "mean",
        }).reset_index()

        logger.info(f"Extracted {len(meta)} unique stations")
        return meta
