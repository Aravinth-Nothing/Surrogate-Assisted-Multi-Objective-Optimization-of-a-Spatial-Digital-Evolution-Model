"""
resource_grid.py

A simple 2D resource grid for local harvesting and regeneration.

Cells are arranged in a GRID_W x GRID_H grid and store:
    - resource_amount
    - max_resource
    - regen_rate

Coordinates passed to harvest and sampling are continuous in [0,1].
"""
from typing import Tuple
import math


class ResourceGrid:
    def __init__(self, grid_w: int = 100, grid_h: int = 100, default_max: float = 20.0, default_regen: float = 0.5):
        self.GRID_W = grid_w
        self.GRID_H = grid_h

        # 2D arrays stored as list-of-lists [y][x]
        self.max_resource = [[default_max for _ in range(self.GRID_W)] for _ in range(self.GRID_H)]
        self.regen_rate = [[default_regen for _ in range(self.GRID_W)] for _ in range(self.GRID_H)]
        self.resource = [[default_max for _ in range(self.GRID_W)] for _ in range(self.GRID_H)]

    def _xy_to_indices(self, x: float, y: float) -> Tuple[int, int]:
        # clamp
        x = max(0.0, min(1.0, x))
        y = max(0.0, min(1.0, y))
        ix = int(x * (self.GRID_W - 1))
        iy = int(y * (self.GRID_H - 1))
        return ix, iy

    def update(self):
        """Regenerate resources across the grid up to max_resource."""
        for j in range(self.GRID_H):
            row_res = self.resource[j]
            row_max = self.max_resource[j]
            row_reg = self.regen_rate[j]
            for i in range(self.GRID_W):
                row_res[i] += row_reg[i]
                if row_res[i] > row_max[i]:
                    row_res[i] = row_max[i]

    def harvest(self, x: float, y: float, amount: float) -> float:
        """Harvest up to `amount` from the cell at (x,y). Returns amount actually taken."""
        ix, iy = self._xy_to_indices(x, y)
        available = self.resource[iy][ix]
        taken = min(available, amount)
        self.resource[iy][ix] = available - taken
        return taken

    def get_local_resource_vector(self, x: float, y: float, radius: float = 0.05) -> Tuple[float, float]:
        """
        Compute a vector pointing toward higher-resource cells within `radius`.
        Returns (dx, dy) in continuous coordinates (not normalized).
        """
        ix, iy = self._xy_to_indices(x, y)
        # convert radius (in [0,1]) to index radius
        r_ix = min(3, max(1, int(radius * max(self.GRID_W, self.GRID_H))))  # Limit radius for performance

        accum_x = 0.0
        accum_y = 0.0
        total_weight = 0.0

        for dj in range(-r_ix, r_ix + 1):
            j = iy + dj
            if j < 0 or j >= self.GRID_H:
                continue
            for di in range(-r_ix, r_ix + 1):
                i = ix + di
                if i < 0 or i >= self.GRID_W:
                    continue
                res = self.resource[j][i]
                if res <= 0.01:  # Skip near-zero weights
                    continue
                # position of cell center in [0,1]
                cell_x = i / (self.GRID_W - 1)
                cell_y = j / (self.GRID_H - 1)
                dx = cell_x - x
                dy = cell_y - y
                dist = math.hypot(dx, dy) + 1e-12
                # weight closer cells higher
                weight = res / dist
                accum_x += dx * weight
                accum_y += dy * weight
                total_weight += weight

        if total_weight <= 0:
            return 0.0, 0.0

        # return the weighted average vector
        return accum_x / total_weight, accum_y / total_weight
