"""Where the drone has been (DECISIONS 31, 31a): the score's true map and the drone's own drifting memory of it."""
from __future__ import annotations

import numpy as np


class GroundMemory:
    """Two maps of the ground in cells of `cell` m over `bounds`: where it really has been (for the score) and where
    it thinks it has been (its own memory, from its position estimate, which it sees)."""

    def __init__(self, bounds, cell: float = 2.0, margin: float = 10.0):
        b = np.asarray(bounds, float)
        self.cell, self.x0, self.y0 = cell, b[0] - margin, b[1] - margin
        shape = (int(np.ceil((b[2] - b[0] + 2 * margin) / cell)) + 1, int(np.ceil((b[3] - b[1] + 2 * margin) / cell)) + 1)
        self.been = np.zeros(shape, bool)
        self.mine = np.zeros(shape, bool)
        self.new_cells = 0

    def _cells(self, xy):
        i = np.floor((xy[..., 0] - self.x0) / self.cell).astype(int)
        j = np.floor((xy[..., 1] - self.y0) / self.cell).astype(int)
        ok = (i >= 0) & (i < self.been.shape[0]) & (j >= 0) & (j < self.been.shape[1])
        return i, j, ok

    def visit(self, pos) -> int:
        """Mark the cell under the true position: 1 if it had never been there."""
        i, j, ok = self._cells(np.asarray(pos[:2], float))
        if not ok or self.been[i, j]:
            return 0
        self.been[i, j] = True
        self.new_cells += 1
        return 1

    def remember(self, pos_est):
        i, j, ok = self._cells(np.asarray(pos_est[:2], float))
        if ok:
            self.mine[i, j] = True

    def view(self, pos_est, nose_xy, rings, sectors: int = 12, spread_deg=(-10.0, 0.0, 10.0)) -> np.ndarray:
        """For each of `sectors` directions (0 = the nose, anticlockwise) at each ring distance: the share of the spots
        there its own memory marks as visited."""
        nose = np.asarray(nose_xy, float) / max(np.linalg.norm(nose_xy), 1e-9)
        left = np.array([-nose[1], nose[0]])
        th = np.arange(sectors)[:, None] * (2 * np.pi / sectors) + np.radians(np.asarray(spread_deg))
        out = []
        for r in rings:
            pts = np.asarray(pos_est[:2]) + r * (np.cos(th)[..., None] * nose + np.sin(th)[..., None] * left)
            i, j, ok = self._cells(pts)
            seen = np.zeros(th.shape)
            seen[ok] = self.mine[i[ok], j[ok]]
            out.append(seen.mean(axis=1))
        return np.concatenate(out)
