"""Weather data ingestion and alignment (Meteostat / NOAA)."""

from pathlib import Path

import pandas as pd

from ..utils.logging import setup_logging

logger = setup_logging(__name__)


class WeatherIngestor:
    """Load hourly weather data and align to trip timestamps.

    Expected CSV columns: timestamp, temperature_c, precipitation_mm,
    wind_speed_kmh, humidity_pct, weather_code.
    """

    REQUIRED_COLS = [
        "timestamp",
        "temperature_c",
        "precipitation_mm",
        "wind_speed_kmh",
        "humidity_pct",
    ]

    def load(self, path: str | Path) -> pd.DataFrame:
        """Load weather CSV, parse timestamps, validate columns.

        Args:
            path: Path to weather CSV file.

        Returns:
            Weather DataFrame with datetime index.
        """
        df = pd.read_csv(path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        missing = [c for c in self.REQUIRED_COLS if c not in df.columns]
        if missing:
            logger.warning(f"Missing weather columns: {missing}")

        df = df.set_index("timestamp").sort_index()
        # Ensure hourly frequency
        df = df.resample("1h").mean().interpolate(method="linear")

        logger.info(f"Loaded weather data: {len(df):,} hours, range: {df.index.min()} to {df.index.max()}")
        return df

    @staticmethod
    def fetch_openmeteo(
        lat: float = 40.7128,
        lon: float = -74.0060,
        start: str = "2025-01-01",
        end: str = "2025-05-31",
    ) -> pd.DataFrame:
        """Fetch hourly weather from Open-Meteo free API (no key required).

        Uses the Open-Meteo Archive API:
            https://archive-api.open-meteo.com/v1/archive

        Args:
            lat, lon: Station coordinates (default NYC).
            start, end: Date range in 'YYYY-MM-DD' format.

        Returns:
            Hourly weather DataFrame with columns matching REQUIRED_COLS
            and a datetime index (UTC).
        """
        import requests

        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start,
            "end_date": end,
            "hourly": "temperature_2m,precipitation,wind_speed_10m,relative_humidity_2m",
            "timezone": "America/New_York",
        }

        logger.info(f"Fetching weather from Open-Meteo: {start} to {end}")
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        data = resp.json()

        hourly = data["hourly"]
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(hourly["time"]),
            "temperature_c": hourly["temperature_2m"],
            "precipitation_mm": hourly["precipitation"],
            "wind_speed_kmh": hourly["wind_speed_10m"],
            "humidity_pct": hourly["relative_humidity_2m"],
        })

        # Convert to UTC (handle DST transitions: nonexistent hours → NaT)
        df["timestamp"] = (
            df["timestamp"]
            .dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
            .dt.tz_convert("UTC")
        )
        df = df.dropna(subset=["timestamp"])
        df = df.set_index("timestamp").sort_index()

        # Fill any gaps with forward-fill then linear interpolation
        df = df.resample("1h").asfreq().ffill(limit=2).interpolate(method="linear")

        logger.info(f"Fetched weather: {len(df):,} hourly records")
        return df

    @staticmethod
    def align_to_hourly(
        weather: pd.DataFrame,
        trip_index: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """Align weather index to trip data hours, filling gaps.

        Args:
            weather: Weather DataFrame with datetime index.
            trip_index: DatetimeIndex from trip data.

        Returns:
            Weather DataFrame covering exactly trip hours.
        """
        # Find common time range
        start = max(weather.index.min(), trip_index.min())
        end = min(weather.index.max(), trip_index.max())

        idx = pd.date_range(start=start, end=end, freq="1h", tz="UTC")
        aligned = weather.reindex(idx).interpolate(method="time")

        logger.info(f"Aligned weather: {len(aligned)} hours")
        return aligned
