"""Chunked CSV parser with type coercion for Citi Bike data."""

import zipfile
from pathlib import Path
from typing import Iterator

import pandas as pd

from ..utils.logging import setup_logging

logger = setup_logging(__name__)


class TripDataParser:
    """Parse monthly Citi Bike CSVs with chunked reading for memory efficiency."""

    DTYPES = {
        "ride_id": "string",
        "rideable_type": "category",
        "start_station_id": "string",
        "end_station_id": "string",
        "start_station_name": "string",
        "end_station_name": "string",
        "start_lat": "float64",
        "start_lng": "float64",
        "end_lat": "float64",
        "end_lng": "float64",
        "member_casual": "category",
    }

    PARSE_DATES = ["started_at", "ended_at"]

    def __init__(self, chunk_size: int = 500_000):
        """
        Args:
            chunk_size: Rows per chunk for memory-safe reading.
        """
        self.chunk_size = chunk_size

    def read_chunked(self, path: str | Path) -> Iterator[pd.DataFrame]:
        """Yield clean chunks from a CSV file (handles .zip automatically).

        Args:
            path: Path to CSV or .zip file.

        Yields:
            Cleaned DataFrame chunks.
        """
        path = Path(path)

        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as zf:
                csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
                with zf.open(csv_name) as f:
                    yield from self._read_chunks(f)
        else:
            yield from self._read_chunks(path)

    def parse_all(self, paths: list[str | Path]) -> pd.DataFrame:
        """Parse and concatenate multiple CSV files.

        Args:
            paths: List of paths to CSV files.

        Returns:
            Combined DataFrame with coerced types.
        """
        chunks = []
        for path in paths:
            logger.info(f"Parsing: {Path(path).name}")
            for chunk in self.read_chunked(path):
                chunks.append(chunk)

        df = pd.concat(chunks, ignore_index=True)
        df = self.coerce_types(df)
        df = self.deduplicate(df)
        logger.info(f"Total trips after parsing: {len(df):,}")
        return df

    def _read_chunks(self, file_or_path) -> Iterator[pd.DataFrame]:
        """Read CSV in chunks, coerce types per chunk."""
        for chunk in pd.read_csv(
            file_or_path,
            dtype=self.DTYPES,
            parse_dates=self.PARSE_DATES,
            chunksize=self.chunk_size,
            low_memory=False,
        ):
            yield chunk

    @staticmethod
    def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
        """Ensure consistent column types after concatenation."""
        if "started_at" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["started_at"]):
            df["started_at"] = pd.to_datetime(df["started_at"], utc=True)
        if "ended_at" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["ended_at"]):
            df["ended_at"] = pd.to_datetime(df["ended_at"], utc=True)
        return df

    @staticmethod
    def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate ride_ids, keeping first occurrence."""
        n_before = len(df)
        df = df.drop_duplicates(subset=["ride_id"], keep="first")
        n_after = len(df)
        if n_before > n_after:
            logger.info(f"Dropped {n_before - n_after} duplicate ride_id(s)")
        return df
