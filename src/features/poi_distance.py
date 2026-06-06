"""Station-to-POI road-network distance computation."""

from pathlib import Path
from typing import Optional

import geopandas as gpd
import numpy as np
import networkx as nx
import osmnx as ox
import pandas as pd
from shapely.geometry import Point

from ..utils.logging import setup_logging
from ..utils.geo import haversine_distance

logger = setup_logging(__name__)


class POIDistanceCalculator:
    """Compute road-network distance from each bike station to nearest POI.

    Currently supports subway stations as the primary POI type, extensible
    to other amenity types (bus stops, parks, etc.).
    """

    POI_TAGS: dict[str, dict[str, str]] = {
        "subway": {"railway": "station", "station": "subway"},
    }

    def __init__(self, buffer_m: int = 1000):
        """
        Args:
            buffer_m: Search buffer (meters) around stations for POI discovery.
        """
        self.buffer_m = buffer_m

    def download_pois(
        self,
        bbox: tuple[float, float, float, float],
        poi_type: str = "subway",
        query: str = "Jersey City, New Jersey, USA",
    ) -> gpd.GeoDataFrame:
        """Download POIs from OSM using OSMnx.

        Args:
            bbox: (north, south, east, west) bounding box.
            poi_type: POI category key into POI_TAGS.
            query: Place name fallback if bbox not used.

        Returns:
            GeoDataFrame of POIs with Point geometry.
        """
        if poi_type not in self.POI_TAGS:
            raise ValueError(f"Unknown POI type: {poi_type}. Available: {list(self.POI_TAGS.keys())}")

        tags = self.POI_TAGS[poi_type]
        logger.info(f"Downloading POIs: {poi_type} ({tags})")

        pois = ox.features_from_place(query, tags=tags)
        pois = pois[pois.geometry.type == "Point"].copy()
        pois = pois.reset_index(drop=True)

        logger.info(f"Downloaded {len(pois)} {poi_type} POIs")
        return pois

    def compute(
        self,
        stations_gdf: gpd.GeoDataFrame,
        graph: nx.MultiDiGraph,
    ) -> pd.DataFrame:
        """Compute road-network distance from each station to nearest POI.

        Args:
            stations_gdf: GeoDataFrame with station_id, lat, lng.
            graph: OSMnx road network graph (projected).

        Returns:
            DataFrame with columns: station_id, poi_type, dist_to_poi_m.
        """
        results = []

        for poi_type in self.POI_TAGS:
            logger.info(f"Computing distances to {poi_type}...")

            # Download POIs
            # Use station centroid to define bounding box
            min_lat, max_lat = stations_gdf["lat"].min(), stations_gdf["lat"].max()
            min_lng, max_lng = stations_gdf["lng"].min(), stations_gdf["lng"].max()
            padding = 0.05  # ~5km buffer
            bbox = (
                max_lat + padding,   # north
                min_lat - padding,   # south
                max_lng + padding,   # east
                min_lng - padding,   # west
            )
            pois = self.download_pois(bbox, poi_type)

            if pois.empty:
                logger.warning(f"No {poi_type} POIs found in area")
                continue

            # For each station, find nearest POI via road network
            for _, station in stations_gdf.iterrows():
                station_point = Point(station["lng"], station["lat"])

                min_dist = np.inf
                for _, poi in pois.iterrows():
                    poi_point = poi.geometry

                    # Quick haversine filter
                    haversine_dist = haversine_distance(
                        station["lat"], station["lng"],
                        poi_point.y, poi_point.x,
                    )
                    if haversine_dist > self.buffer_m * 3:
                        continue

                    # Project and find nearest node
                    try:
                        station_node = ox.nearest_nodes(
                            graph,
                            X=station_point.x,
                            Y=station_point.y,
                        )
                        poi_node = ox.nearest_nodes(
                            graph,
                            X=poi_point.x,
                            Y=poi_point.y,
                        )
                        road_dist = nx.shortest_path_length(
                            graph,
                            source=station_node,
                            target=poi_node,
                            weight="length",
                            method="dijkstra",
                        )
                        min_dist = min(min_dist, road_dist)
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        min_dist = min(min_dist, haversine_dist)

                results.append({
                    "station_id": station["station_id"],
                    "poi_type": poi_type,
                    "dist_to_poi_m": min_dist if min_dist < np.inf else -1.0,
                })

            logger.info(f"Computed distances for {len(results)} stations to {poi_type}")

        return pd.DataFrame(results)
