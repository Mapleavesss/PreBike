"""Geographic utility functions: CRS transforms, distance helpers."""

import numpy as np
import geopandas as gpd
import pyproj
from shapely.geometry import Point
from typing import Tuple


def project_geodataframe(
    gdf: gpd.GeoDataFrame,
    src_crs: str = "EPSG:4326",
    dst_crs: str = "EPSG:32618",
) -> gpd.GeoDataFrame:
    """Reproject a GeoDataFrame from geographic to projected CRS (meters).

    Args:
        gdf: Input GeoDataFrame with WGS84 geometry.
        src_crs: Source CRS (default WGS84).
        dst_crs: Target projected CRS (default UTM 18N for NYC/NJ).

    Returns:
        Reprojected GeoDataFrame.
    """
    if gdf.crs is None:
        gdf = gdf.set_crs(src_crs)
    return gdf.to_crs(dst_crs)


def latlng_to_utm(
    lat: float,
    lng: float,
    dst_crs: str = "EPSG:32618",
) -> Tuple[float, float]:
    """Convert single (lat, lng) to projected (x, y) in meters.

    Returns:
        (x, y) tuple in projected coordinates.
    """
    transformer = pyproj.Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    x, y = transformer.transform(lng, lat)
    return x, y


def haversine_distance(
    lat1: float, lng1: float,
    lat2: float, lng2: float,
) -> float:
    """Haversine great-circle distance in meters between two WGS84 points."""
    R = 6371000  # Earth radius in meters
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lng2 - lng1)

    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


def build_station_gdf(
    station_ids: list[str],
    lats: list[float],
    lngs: list[float],
    crs: str = "EPSG:4326",
) -> gpd.GeoDataFrame:
    """Build a GeoDataFrame from station coordinate lists.

    Returns:
        GeoDataFrame with station_id, lat, lng, and Point geometry.
    """
    geometry = [Point(lng, lat) for lat, lng in zip(lats, lngs)]
    gdf = gpd.GeoDataFrame(
        {"station_id": station_ids, "lat": lats, "lng": lngs},
        geometry=geometry,
        crs=crs,
    )
    return gdf
