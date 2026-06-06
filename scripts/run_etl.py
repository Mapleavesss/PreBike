#!/usr/bin/env python3
"""Quick ETL test: parse, clean, aggregate the 202504 data."""

import sys
from pathlib import Path

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.etl.parser import TripDataParser
from src.etl.cleaner import TripCleaner
from src.etl.aggregator import HourlyAggregator

DATA_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

csv_path = DATA_DIR / "JC-202504-citibike-tripdata.csv"
if not csv_path.exists():
    print(f"ERROR: {csv_path} not found!")
    sys.exit(1)

# ----- Step 1: Parse -----
print("=" * 60)
print("STEP 1: Parse CSV...")
parser = TripDataParser(chunk_size=200_000)
df = parser.parse_all([csv_path])
print(f"  Trips loaded: {len(df):,}")
print(f"  Columns: {list(df.columns)}")
print(f"  Time range: {df['started_at'].min()} -> {df['started_at'].max()}")

# ----- Step 2: Clean -----
print("\n" + "=" * 60)
print("STEP 2: Clean...")
cleaner = TripCleaner()
df = cleaner.drop_null_stations(df)
df = cleaner.drop_zero_coords(df)
df = cleaner.remove_short_trips(df, min_seconds=60)
print(f"  Trips after cleaning: {len(df):,}")

# ----- Step 3: Extract station metadata -----
print("\n" + "=" * 60)
print("STEP 3: Extract station metadata...")
station_meta = HourlyAggregator.extract_station_metadata(df)
print(f"  Unique stations: {len(station_meta)}")
print(f"  Sample stations:\n{station_meta.head(10).to_string()}")

# Save station metadata
station_meta.to_parquet(PROCESSED_DIR / "station_metadata.parquet")
print(f"  Saved to {PROCESSED_DIR / 'station_metadata.parquet'}")

# ----- Step 4: Aggregate hourly -----
print("\n" + "=" * 60)
print("STEP 4: Aggregate hourly demand...")
agg = HourlyAggregator()
hourly = agg.aggregate(df, freq="1h")
print(f"  Hourly records: {len(hourly):,}")
print(f"  Stations in hourly: {hourly['station_id'].nunique()}")
print(f"  Hour range: {hourly['hour'].min()}-{hourly['hour'].max()}")

# Save hourly demand
hourly.to_parquet(PROCESSED_DIR / "trips_hourly.parquet")
print(f"  Saved to {PROCESSED_DIR / 'trips_hourly.parquet'}")

print("\n" + "=" * 60)
print("ETL COMPLETE!")
print(f"  Stations: {len(station_meta)}")
print(f"  Hourly records: {len(hourly):,}")
print(f"  Total trips cleaned: {len(df):,}")

# Quick stats
print("\n--- Hourly demand stats ---")
print(hourly[["out_flow", "in_flow", "net_flow"]].describe())
