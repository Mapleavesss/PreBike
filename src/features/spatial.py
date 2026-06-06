"""OSM road network builder and station-to-station road distance matrix."""

from pathlib import Path
from typing import Optional

import networkx as nx
import numpy as np
import geopandas as gpd
import osmnx as ox
from shapely.geometry import Point

from ..utils.logging import setup_logging
from ..utils.geo import haversine_distance, project_geodataframe

logger = setup_logging(__name__)


class RoadNetworkBuilder:
    """Build OSM road network graph and compute station-to-station road distances.

    Uses OSMnx to fetch drivable road network, then computes shortest-path
    distances along the road graph (not Euclidean).
    """

    def __init__(self, crs_proj: str = "EPSG:32618"):
        """
        Args:
            crs_proj: Projected CRS (meters) for distance computation.
                      EPSG:32618 = UTM zone 18N (covers NYC + Jersey City).
        """
        self.crs_proj = crs_proj
        self.crs_wgs84 = "EPSG:4326"
        self.graph: Optional[nx.MultiDiGraph] = None
        self._nodes = None

    def download_network(
        self,
        bbox: Optional[tuple[float, float, float, float]] = None,
        network_type: str = "drive",
        query: str = "Jersey City, New Jersey, USA",
    ) -> nx.MultiDiGraph:
        """Download drivable road network from OSM via OSMnx.

        Args:
            bbox: (north, south, east, west) bounding box. If None, uses query.
            network_type: OSMnx network type ('drive', 'bike', 'walk').
            query: Place name for geocoding (used if bbox is None).

        Returns:
            NetworkX MultiDiGraph of the road network.
        """
        logger.info(f"Downloading OSM network: {query or bbox}")

        if bbox:
            self.graph = ox.graph_from_bbox(
                bbox=bbox,
                network_type=network_type,
                truncate_by_edge=True,
            )
        else:
            self.graph = ox.graph_from_place(
                query,
                network_type=network_type,
            )

        # Project graph to UTM for distance computation
        self.graph = ox.project_graph(self.graph, to_crs=self.crs_proj)
        self._nodes = None  # reset cache

        n_nodes = len(self.graph.nodes)
        n_edges = len(self.graph.edges)
        logger.info(f"Downloaded road network: {n_nodes:,} nodes, {n_edges:,} edges")
        return self.graph

    def save_graph(self, path: str | Path) -> None:
        """Save OSMnx graph to GraphML file for later loading.

        Args:
            path: Output path (e.g. 'data/external/nyc_road_network.graphml').
        """
        if self.graph is None:
            raise ValueError("No graph loaded. Call download_network() first.")
        ox.save_graphml(self.graph, filepath=str(path))
        logger.info(f"Graph saved to {path}")

    def load_graph(self, path: str | Path) -> nx.MultiDiGraph:
        """Load previously saved GraphML file.

        Args:
            path: Path to .graphml file.

        Returns:
            NetworkX MultiDiGraph.
        """
        self.graph = ox.load_graphml(filepath=str(path))
        self.graph = ox.project_graph(self.graph, to_crs=self.crs_proj)
        self._nodes = None
        logger.info(f"Graph loaded from {path}")
        return self.graph

    def _get_nearest_node(self, lat: float, lng: float) -> int:
        """Find the nearest OSM node to a (lat, lng) WGS84 point.

        Args:
            lat, lng: Coordinates in WGS84.

        Returns:
            OSM node ID.
        """
        if self.graph is None:
            raise ValueError("Graph not loaded. Call download_network() or load_graph() first.")

        # Project point to graph's CRS
        point = Point(lng, lat)
        gdf_point = gpd.GeoDataFrame(geometry=[point], crs=self.crs_wgs84)
        gdf_point = gdf_point.to_crs(self.crs_proj)
        x, y = gdf_point.geometry.iloc[0].x, gdf_point.geometry.iloc[0].y

        return ox.nearest_nodes(self.graph, X=x, Y=y)

    def compute_station_distance_matrix(
        self,
        stations_gdf: gpd.GeoDataFrame,
        max_distance_m: float = 10_000,
    ) -> np.ndarray:
        """Compute road-network shortest-path distance matrix between stations.

        For each pair of stations, finds the shortest path along the road graph
        using Dijkstra's algorithm. Falls back to haversine distance if no
        path exists (within max_distance_m threshold).

        Args:
            stations_gdf: GeoDataFrame with station_id, lat, lng columns.
            max_distance_m: Maximum distance threshold; beyond this, skip
                explicit routing (returns haversine).

        Returns:
            (N, N) float array of road-network distances in meters.
        """
        n = len(stations_gdf)
        dist_matrix = np.full((n, n), np.inf)

        # Find nearest OSM node for each station
        osm_nodes = []
        for i, row in stations_gdf.iterrows():
            node = self._get_nearest_node(row["lat"], row["lng"])
            osm_nodes.append(node)

        logger.info(f"Computing road distance matrix ({n} × {n}) ...")

        # Compute shortest-path distances
        for i in range(n):
            # Self-distance = 0
            dist_matrix[i, i] = 0.0

            for j in range(i + 1, n):
                try:
                    # Compute shortest path length
                    length = nx.shortest_path_length(
                        self.graph,
                        source=osm_nodes[i],
                        target=osm_nodes[j],
                        weight="length",
                        method="dijkstra",
                    )
                    dist_matrix[i, j] = length
                    dist_matrix[j, i] = length
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    # Fallback: 2× haversine (both directions)
                    haversine = haversine_distance(
                        stations_gdf.iloc[i]["lat"],
                        stations_gdf.iloc[i]["lng"],
                        stations_gdf.iloc[j]["lat"],
                        stations_gdf.iloc[j]["lng"],
                    )
                    fallback = min(haversine * 1.5, max_distance_m)
                    dist_matrix[i, j] = fallback
                    dist_matrix[j, i] = fallback

            if (i + 1) % 20 == 0:
                logger.info(f"  Progress: {i + 1}/{n} stations done")

        logger.info("Road distance matrix computation complete")
        return dist_matrix
