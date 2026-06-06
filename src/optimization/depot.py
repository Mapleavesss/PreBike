"""Depot location selection strategies for VRP."""

import numpy as np
import geopandas as gpd
import networkx as nx
from sklearn.cluster import KMeans

from ..utils.logging import setup_logging

logger = setup_logging(__name__)


class DepotSelector:
    """Select optimal depot locations for bike rebalancing VRP.

    Available methods:
        - capacity_weighted: Use stations with the highest dock capacity
        - kmeans_centroid: K-means cluster centers (pick nearest station)
        - max_centrality: Stations with highest betweenness centrality
        - explicit: User-provided station IDs
    """

    def __init__(self, method: str = "capacity_weighted"):
        """
        Args:
            method: Depot selection method.
        """
        if method not in ("capacity_weighted", "kmeans_centroid", "max_centrality", "explicit"):
            raise ValueError(f"Unknown depot method: {method}")
        self.method = method

    def select(
        self,
        stations_gdf: gpd.GeoDataFrame,
        road_graph: nx.MultiDiGraph | None = None,
        n_depots: int = 3,
    ) -> list[str]:
        """Select depot stations.

        Args:
            stations_gdf: GeoDataFrame with station_id, lat, lng, and capacity.
            road_graph: OSM road network graph (needed for max_centrality).
            n_depots: Number of depots to select.

        Returns:
            List of station IDs to use as depots.
        """
        if self.method == "capacity_weighted":
            return self._capacity_weighted(stations_gdf, n_depots)
        elif self.method == "kmeans_centroid":
            return self._kmeans_centroid(stations_gdf, n_depots)
        elif self.method == "max_centrality":
            return self._max_centrality(stations_gdf, road_graph, n_depots)
        else:
            raise NotImplementedError(f"Method '{self.method}' needs explicit station list")

    def _capacity_weighted(
        self,
        stations_gdf: gpd.GeoDataFrame,
        n_depots: int,
    ) -> list[str]:
        """Select stations with the highest dock capacity as depots.

        Assumes 'station_id' column and optionally 'capacity'.
        If no capacity column, uses degree centrality from spatial distribution.
        """
        if "capacity" in stations_gdf.columns:
            top = stations_gdf.nlargest(n_depots, "capacity")
        else:
            # Fallback: stations with most surrounding neighbors
            coords = np.vstack([
                stations_gdf["lat"].values,
                stations_gdf["lng"].values,
            ]).T
            from sklearn.neighbors import NearestNeighbors
            nn = NearestNeighbors(n_neighbors=min(10, len(stations_gdf)))
            nn.fit(coords)
            distances, _ = nn.kneighbors(coords)
            # Centrality: lower mean distance = more central
            centrality = distances.mean(axis=1)
            top_idx = np.argsort(centrality)[:n_depots]
            top = stations_gdf.iloc[top_idx]

        depots = top["station_id"].tolist()
        logger.info(f"Depot selection ({self.method}): {depots}")
        return depots

    def _kmeans_centroid(
        self,
        stations_gdf: gpd.GeoDataFrame,
        n_depots: int,
    ) -> list[str]:
        """Use K-means to find n_depots cluster centers, then pick nearest stations."""
        coords = np.vstack([
            stations_gdf["lat"].values,
            stations_gdf["lng"].values,
        ]).T

        kmeans = KMeans(n_clusters=n_depots, random_state=42, n_init=10)
        kmeans.fit(coords)
        centroids = kmeans.cluster_centers_

        depots = []
        for centroid in centroids:
            distances = np.sqrt(
                (stations_gdf["lat"].values - centroid[0]) ** 2
                + (stations_gdf["lng"].values - centroid[1]) ** 2
            )
            nearest_idx = np.argmin(distances)
            depots.append(str(stations_gdf.iloc[nearest_idx]["station_id"]))

        logger.info(f"Depot selection (k-means): {depots}")
        return depots

    def _max_centrality(
        self,
        stations_gdf: gpd.GeoDataFrame,
        road_graph: nx.MultiDiGraph | None,
        n_depots: int,
    ) -> list[str]:
        """Select stations with highest betweenness centrality in road graph."""
        if road_graph is None:
            logger.warning("No road graph provided, falling back to capacity_weighted")
            return self._capacity_weighted(stations_gdf, n_depots)

        centrality = nx.betweenness_centrality(road_graph, weight="length", k=min(100, len(road_graph)))
        # Find stations nearest to high-centrality nodes
        import osmnx as ox
        station_centrality = []
        for _, row in stations_gdf.iterrows():
            node = ox.nearest_nodes(road_graph, X=row["lng"], Y=row["lat"])
            station_centrality.append(centrality.get(node, 0))

        stations_gdf = stations_gdf.copy()
        stations_gdf["centrality"] = station_centrality
        top = stations_gdf.nlargest(n_depots, "centrality")

        depots = top["station_id"].tolist()
        logger.info(f"Depot selection (max_centrality): {depots}")
        return depots

    @staticmethod
    def set_explicit(station_ids: list[str]) -> list[str]:
        """Return an explicit list of depot station IDs."""
        logger.info(f"Depot selection (explicit): {station_ids}")
        return station_ids
