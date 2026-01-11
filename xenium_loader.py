"""Per-spot Xenium/Visium loader for visualization and downstream modeling."""

import os
from typing import Tuple, Optional

import numpy as np
import scanpy as sc
import tifffile


class XVHE:
    """Load H&E patches, Visium spot expression, and Xenium cells per spot.

    Notes:
    - This is intended for visualization and per-spot batching.
    - Shapes are kept as-is to avoid assumptions; normalize downstream.
    """

    def __init__(self, batch: str, sample: str, root: str, img_size: int = 512):
        sample_root = os.path.join(root, batch, sample)
        self.half_size = round(img_size / 2)

        he_path = os.path.join(sample_root, "he_image.tiff")
        xenium_path = os.path.join(sample_root, "xenium_adata.h5ad")
        visium_path = os.path.join(sample_root, "visium_adata.h5ad")

        self.he = tifffile.imread(he_path)
        self.xenium = sc.read_h5ad(xenium_path)
        self.visium = sc.read_h5ad(visium_path)

        if "spatial" not in self.visium.obsm:
            raise KeyError("visium.obsm must contain 'spatial' coordinates.")

        if "spatial_v3_(warped)" not in self.xenium.obsm:
            raise KeyError("xenium.obsm must contain 'spatial_v3_(warped)' coordinates.")

        self.xs = [round(x) for x, _ in self.visium.obsm["spatial"]]
        self.ys = [round(y) for _, y in self.visium.obsm["spatial"]]

    def __len__(self) -> int:
        return len(self.visium)

    def _spot_bounds(self, idx: int) -> Tuple[int, int, int, int]:
        xmin = self.xs[idx] - self.half_size
        ymin = self.ys[idx] - self.half_size
        xmax = self.xs[idx] + self.half_size
        ymax = self.ys[idx] + self.half_size
        return xmin, ymin, xmax, ymax

    def __getitem__(self, idx: int):
        xmin, ymin, xmax, ymax = self._spot_bounds(idx)

        coords = self.xenium.obsm["spatial_v3_(warped)"]
        cells_index = [
            i
            for i, (x, y) in enumerate(coords)
            if (x > xmin) and (x <= xmax) and (y > ymin) and (y <= ymax)
        ]

        he_patch = self.he[ymin:ymax, xmin:xmax, :]
        visium_spot = np.asarray(self.visium[idx].copy().X.todense())
        xenium_cells = np.asarray(self.xenium.copy()[cells_index].X.todense())
        cell_coords = coords[cells_index] - (xmin, ymin)

        return he_patch, visium_spot, cell_coords, xenium_cells

    def spot_graph_inputs(self, idx: int):
        """Return per-spot cells and coordinates for graph construction.

        This is a helper to build adjacency with squidpy or kNN.
        """
        _, _, cell_coords, xenium_cells = self[idx]
        return xenium_cells, cell_coords


def demo_visualize(dataset: "XVHE", idx: Optional[int] = None):
    """Minimal visualization helper for a single Visium spot."""
    import random
    import matplotlib.pyplot as plt

    if idx is None:
        idx = random.sample(range(len(dataset)), 1)[0]

    he_patch, visium_spot, cell_coords, xenium_cells = dataset[idx]

    plt.imshow(he_patch)
    xs, ys = [x for x, _ in cell_coords], [y for _, y in cell_coords]
    plt.scatter(xs, ys, s=3)
    plt.axis("off")
    plt.show()

    print(f"Visium ST shape: {visium_spot.shape}")
    print(f"Xenium ST shape: {xenium_cells.shape}")
