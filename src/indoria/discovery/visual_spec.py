"""Frozen semantics of the Blind Visual Serendipity Lane (candidate-independent, truth-free).

Nothing here depends on candidates, truth, catalogs or on whether a field "looks interesting". The
specification hash is pinned by the freeze package. This module imports no truth, scoring, provider,
acceptance or sealing-gate module (tested).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

PRODUCTS = ("science-registered", "science-native", "arm-a-residual", "arm-b-difference")
PRODUCT_LABEL = {
    "science-registered": ("SCIENCE", "SKY-REGISTERED"),
    "science-native": ("SCIENCE", "NATIVE-DETECTOR"),
    "arm-a-residual": ("ARM A LEAVE-ONE-OUT RESIDUAL", "SKY-REGISTERED"),
    "arm-b-difference": ("ARM B ARCHIVE DIFFERENCE", "SKY-REGISTERED"),
}
CATEGORIES = ("NOTHING_NOTED", "MOVING", "ONE_FRAME_EVENT", "VARIABLE_OR_TRANSIENT", "TRAIL_OR_GLINT", "DETECTOR_LIKE", "OTHER_WEIRD")
WINDOW_REVIEW_STATUS = ("REVIEWED", "NOT_REVIEWED")


@dataclass(frozen=True)
class VisualSpec:
    spec_id: str = "indoria-blind-visual-serendipity-v1"
    grid_rows: int = 3
    grid_cols: int = 3
    # Tile cores partition the quadrant exactly once: edge k = round(k * length / 3). Display halo only.
    display_halo_px: int = 16
    # Display scaling: one frozen linear stretch per animation (product x tile), shared by every frame, from
    # the pooled finite pixels of all frames of that animation (core + halo): lo = median - 2 s, hi = median + 8 s,
    # s = 1.4826 * MAD of the pooled values (s -> 1.0 if not positive). Non-finite pixels display at lo.
    stretch_lo_sigma: float = 2.0
    stretch_hi_sigma: float = 8.0
    mad_to_sigma: float = 1.4826
    # Output: 8-bit stretch quantised to this many grey levels for GIF/PNG alike (deterministic).
    grey_levels: int = 64
    pixel_scale: int = 1  # native pixels shown 1:1; no resampling of any displayed frame beyond the product's own registration warp
    gif_frame_ms: int = 700
    banner_px: int = 44
    banner_font_px: int = 13
    contact_columns: int = 3
    thumb_px: int = 160
    soft_size_cap_mib: int = 48  # exceeding is recorded as a typed OVERSIZE note; nothing is silently dropped
    zip_timestamp: tuple[int, int, int, int, int, int] = (1980, 1, 1, 0, 0, 0)
    orientation: str = (
        "Displayed with +x to the right and +y up (array row 0 at the bottom). Registered products use the pixel grid "
        "of the chronologically first exposure; native-detector products use each exposure's own detector grid. "
        "Sky orientation follows the reference WCS (not rotated); the window manifest gives the position angle of "
        "north measured from +y toward +x (east-left if the WCS has the usual ZTF parity)."
    )
    registered_method: str = (
        "indoria.discovery.differencing.warp (cubic spline, V4 registration config) of background-subtracted "
        "science onto the first exposure's grid; Arm A residual = leave_one_out with window_scales; Arm B = the archive "
        "difference product warped with the same routine; background = differencing.background_subtract."
    )
    native_method: str = "background_subtract(image) only: arithmetic subtraction, no interpolation or resampling"
    review_match_arcsec: float = 10.0  # post-truth only: mark vs candidate/known-object/diagnostic association
    review_mask_search_px: int = 3

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, default=list).encode()).hexdigest()


VISUAL = VisualSpec()


def tile_edges(length: int, parts: int = 3) -> list[int]:
    edges = [round(k * length / parts) for k in range(parts + 1)]
    if any(b <= a for a, b in zip(edges, edges[1:], strict=False)):
        raise ValueError("degenerate visual tile edges")
    return edges


@dataclass(frozen=True)
class VisualTile:
    row: int
    col: int
    core: tuple[int, int, int, int]  # x0, x1, y0, y1 half-open
    outer: tuple[int, int, int, int]

    @property
    def name(self) -> str:
        return f"r{self.row}c{self.col}"


def plan_visual_tiles(ny: int, nx: int, spec: VisualSpec = VISUAL) -> list[VisualTile]:
    xe, ye = tile_edges(nx, spec.grid_cols), tile_edges(ny, spec.grid_rows)
    h = spec.display_halo_px
    return [
        VisualTile(r, c, (x0, x1, y0, y1), (max(0, x0 - h), min(nx, x1 + h), max(0, y0 - h), min(ny, y1 + h)))
        for r, (y0, y1) in enumerate(zip(ye, ye[1:], strict=False))
        for c, (x0, x1) in enumerate(zip(xe, xe[1:], strict=False))
    ]


def tile_coverage(ny: int, nx: int, tiles: list[VisualTile]) -> dict:
    import numpy as np

    count = np.zeros((ny, nx), np.uint8)
    for t in tiles:
        x0, x1, y0, y1 = t.core
        count[y0:y1, x0:x1] += 1
    return {"pixels": int(count.size), "min": int(count.min()), "max": int(count.max()), "complete_exactly_once": bool((count == 1).all())}


def contact_layout(n: int, spec: VisualSpec = VISUAL) -> tuple[int, int]:
    cols = min(spec.contact_columns, max(n, 1))
    return -(-n // cols), cols  # rows, cols  (four to six frames -> 2 x 3; five leave one cell empty)
