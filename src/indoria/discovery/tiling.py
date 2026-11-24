"""Deterministic overlapping tile geometry for full-quadrant processing."""

from __future__ import annotations

from dataclasses import dataclass

from indoria.discovery.config import TilingConfig


@dataclass(frozen=True)
class Tile:
    row: int
    col: int
    core: tuple[int, int, int, int]  # x0, x1, y0, y1 (half open) on the reference grid
    outer: tuple[int, int, int, int]  # core plus halo, clipped to the grid

    @property
    def name(self) -> str:
        return f"t{self.row}_{self.col}"

    def owns(self, x: float, y: float) -> bool:
        x0, x1, y0, y1 = self.core
        return x0 <= x < x1 and y0 <= y < y1


def _edges(length: int, cfg: TilingConfig) -> list[int]:
    n = max(1, round(length / cfg.core_target_px))
    align = cfg.core_edge_alignment_px
    edges = [0]
    for k in range(1, n):
        edges.append(int(round(k * length / n / align)) * align)
    edges.append(length)
    if any(b <= a for a, b in zip(edges, edges[1:], strict=False)):
        raise ValueError("degenerate tile edges")
    return edges


def plan_tiles(ny: int, nx: int, cfg: TilingConfig | None = None) -> list[Tile]:
    cfg = cfg or TilingConfig()
    xe, ye = _edges(nx, cfg), _edges(ny, cfg)
    tiles = []
    for r, (y0, y1) in enumerate(zip(ye, ye[1:], strict=False)):
        for c, (x0, x1) in enumerate(zip(xe, xe[1:], strict=False)):
            outer = (
                max(0, x0 - cfg.halo_px), min(nx, x1 + cfg.halo_px),
                max(0, y0 - cfg.halo_px), min(ny, y1 + cfg.halo_px),
            )
            tiles.append(Tile(r, c, (x0, x1, y0, y1), outer))
    return tiles


def coverage_report(ny: int, nx: int, tiles: list[Tile]) -> dict:
    """Prove cores partition the grid exactly once and every outer window contains its core+halo."""
    import numpy as np

    count = np.zeros((ny, nx), dtype=np.uint8)
    for t in tiles:
        x0, x1, y0, y1 = t.core
        count[y0:y1, x0:x1] += 1
        ox0, ox1, oy0, oy1 = t.outer
        assert ox0 <= x0 and ox1 >= x1 and oy0 <= y0 and oy1 >= y1
    return {
        "grid_shape_yx": [ny, nx],
        "tiles": len(tiles),
        "min_core_coverage": int(count.min()),
        "max_core_coverage": int(count.max()),
        "uncovered_pixels": int((count == 0).sum()),
        "multiply_covered_pixels": int((count > 1).sum()),
        "complete_exactly_once": bool(count.min() == 1 and count.max() == 1),
    }
