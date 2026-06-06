"""K-nearest-neighbors spatial weight matrix using PySAL."""

import numpy as np
from scipy.sparse import csr_matrix
import libpysal
from libpysal import weights

from ..utils.logging import setup_logging

logger = setup_logging(__name__)


class KNNWeightMatrix:
    """Build K-nearest-neighbors spatial weight matrix based on station coordinates.

    Output adjacency matrix is suitable for use as edge_index in PyTorch Geometric.
    """

    def __init__(self, k: int = 5, adaptive: bool = False):
        """
        Args:
            k: Number of nearest neighbors.
            adaptive: If True, use adaptive Gaussian kernel weights.
                      If False, use uniform 0/1 binary weights.
        """
        self.k = k
        self.adaptive = adaptive

    def build(
        self,
        coords: np.ndarray,
    ) -> tuple[libpysal.weights.W, csr_matrix]:
        """Build KNN weight matrix from projected (x, y) coordinates.

        Args:
            coords: (N, 2) array of projected coordinates in meters.

        Returns:
            w: PySAL W object (for Moran's I, spatial statistics).
            adj: (N, N) sparse adjacency matrix suitable for PyG edge_index.
        """
        n = coords.shape[0]
        logger.info(f"Building KNN weight matrix: k={self.k}, n={n} stations")

        if self.adaptive:
            w = weights.Kernel(
                coords,
                k=self.k,
                function="gaussian",
                fixed=False,
            )
            logger.info(f"Adaptive Gaussian KNN weights built")
        else:
            w = weights.KNN(
                coords,
                k=self.k,
            )
            # Transform to row-standardized binary weights
            w.transform = "r"
            logger.info(f"Binary KNN weights built (k={self.k})")

        # Convert PySAL W to scipy sparse matrix
        adj = w.sparse
        logger.info(f"Adjacency matrix shape: {adj.shape}, non-zero: {adj.nnz}")

        return w, adj.tocsr()

    @staticmethod
    def to_edge_index(adj: csr_matrix) -> tuple[np.ndarray, np.ndarray]:
        """Convert sparse adjacency matrix to PyG edge_index format.

        Args:
            adj: (N, N) sparse adjacency matrix.

        Returns:
            edge_index: (2, E) array of edge indices.
            edge_weight: (E,) array of edge weights.
        """
        coo = adj.tocoo()
        edge_index = np.vstack([coo.row, coo.col])
        edge_weight = coo.data
        return edge_index, edge_weight
