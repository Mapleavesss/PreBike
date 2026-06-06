"""Monthly Citi Bike trip data downloader from AWS S3."""

import io
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from ..utils.logging import setup_logging

logger = setup_logging(__name__)


class TripDataDownloader:
    """Download monthly Citi Bike trip CSVs from the public S3 bucket.

    URLs follow the pattern:
        https://s3.amazonaws.com/tripdata/JC-YYYYMM-citibike-tripdata.csv.zip
    """

    BASE_URL = "https://s3.amazonaws.com/tripdata/"

    def __init__(self, data_dir: str | Path, months: list[str]):
        """
        Args:
            data_dir: Directory to save downloaded files.
            months: List of "YYYYMM" strings, e.g. ["202503", "202504"].
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.months = months

    def download(self, overwrite: bool = False) -> list[Path]:
        """Download specified months. Skips existing unless overwrite=True.

        Returns:
            List of paths to downloaded CSV files (unzipped).
        """
        paths = []
        for month in self.months:
            url = self._build_url(month)
            zip_path = self.data_dir / f"JC-{month}-citibike-tripdata.csv.zip"
            csv_path = self.data_dir / f"JC-{month}-citibike-tripdata.csv"

            if csv_path.exists() and not overwrite:
                logger.info(f"Already exists, skipping: {csv_path.name}")
                paths.append(csv_path)
                continue

            logger.info(f"Downloading: {url}")
            resp = requests.get(url, stream=True, timeout=300)
            resp.raise_for_status()

            total = int(resp.headers.get("content-length", 0))
            with open(zip_path, "wb") as f:
                with tqdm(total=total, unit="B", unit_scale=True, desc=month) as pbar:
                    for chunk in resp.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))

            # Extract CSV from zip
            with zipfile.ZipFile(zip_path) as zf:
                csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
                with zf.open(csv_name) as src, open(csv_path, "wb") as dst:
                    dst.write(src.read())

            logger.info(f"Saved: {csv_path}")
            paths.append(csv_path)

        return paths

    def _build_url(self, month: str) -> str:
        """Construct the full S3 URL for a given month."""
        return f"{self.BASE_URL}JC-{month}-citibike-tripdata.csv.zip"
