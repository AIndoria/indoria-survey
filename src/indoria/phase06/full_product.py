"""Representative full-quadrant products and pixel-derived qualified support (Package 0).

A synthetic ZTF-like quadrant is a real 3072 x 3080 pixel array, not detector-sized metadata backed
by a smaller searched crop. This module owns the pixel-level operations that are independent of the
sequence logic:

* native-scale image generation and source planting in detector coordinates;
* registration of a native product onto the common search grid with the frozen 30 arcsec edge
  erosion folded into the registered mask (coordinate mappings are evaluated on a coarse knot grid
  and cubic-interpolated; the transient workspace is bounded by the band size);
* calibration-hull validity folded into the same mask;
* qualified support: the pixels that leave-one-out subtraction and the peak search can actually use
  (own mask, at least three other usable same-date frames, a finite background, the complete peak
  template neighbourhood) -- the single definition consumed by target and null searches; and
* a certified inscribed rectangle summary of that support, verified pixel-by-pixel against the
  support (internal holes included) so that a rectangle never claims unsearched area.

The 512-pixel crop of the earlier fixture is not support for a detector-sized product; see
``LegacyCropSupportError``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.wcs import WCS
from scipy.ndimage import binary_erosion, map_coordinates

from indoria.phase06.geometry import Rect

DETECTOR_SHAPE_YX = (3072, 3080)
DETECTOR_SCALE_ARCSEC = 1.0124
EDGE_EROSION_ARCSEC = 30.0
EDGE_EROSION_PX = math.ceil(EDGE_EROSION_ARCSEC / DETECTOR_SCALE_ARCSEC)
KNOT_PX = 16
BAND_ROWS = 128
# Peak templates are 7 x 7 stamps; the search needs the complete stamp inside qualified pixels.
TEMPLATE_HALO_PX = 3
COARSE_RECT_CELL_PX = 8


class LegacyCropSupportError(RuntimeError):
    """A 512-pixel crop (or any non-pixel-derived rectangle) was offered as product support."""


def full_quadrant_shape_ok(shape_yx: tuple[int, int]) -> bool:
    return tuple(shape_yx) == DETECTOR_SHAPE_YX


# --------------------------------------------------------------------------------- generation
def plant_gaussian(
    image: np.ndarray, x: float, y: float, amplitude: float, sigma: float = 1.1, radius: int = 5
) -> None:
    """Add a circular Gaussian stamp in place (detector pixel coordinates)."""

    if not (-radius < x < image.shape[1] + radius and -radius < y < image.shape[0] + radius):
        return
    ix0, iy0 = round(x), round(y)
    x_lo, x_hi = max(0, ix0 - radius), min(image.shape[1], ix0 + radius + 1)
    y_lo, y_hi = max(0, iy0 - radius), min(image.shape[0], iy0 + radius + 1)
    if x_lo >= x_hi or y_lo >= y_hi:
        return
    xs = np.arange(x_lo, x_hi, dtype=np.float64)
    ys = np.arange(y_lo, y_hi, dtype=np.float64)
    stamp = amplitude * np.exp(
        -((xs[None, :] - x) ** 2 + (ys[:, None] - y) ** 2) / (2.0 * sigma**2)
    )
    image[y_lo:y_hi, x_lo:x_hi] += stamp.astype(np.float32)


def native_noise_image(seed: int, shape_yx: tuple[int, int] = DETECTOR_SHAPE_YX) -> np.ndarray:
    """Deterministic native-scale noise plane (float32, sigma 0.85)."""

    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape_yx, dtype=np.float32) * np.float32(0.85)).astype(np.float32)


# ------------------------------------------------------------------------------- coarse mappings
def _knots(length: int) -> np.ndarray:
    return np.arange(0, length + KNOT_PX, KNOT_PX, dtype=np.float64)


def knot_mapping(
    fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, ...]], shape_yx: tuple[int, int]
) -> tuple[np.ndarray, ...]:
    """Evaluate ``fn(x, y) -> arrays`` on the coarse knot mesh (rows = y knots)."""

    height, width = shape_yx
    kx, ky = np.meshgrid(_knots(width), _knots(height))
    return tuple(np.asarray(value, dtype=np.float64) for value in fn(kx, ky))


def interpolate_band(knots: np.ndarray, rows: slice, width: int) -> np.ndarray:
    """Cubic-interpolate a knot-mesh array onto the full-resolution pixels of a row band."""

    yy, xx = np.meshgrid(
        np.arange(rows.start, rows.stop, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    return map_coordinates(
        knots, [yy / KNOT_PX, xx / KNOT_PX], order=3, mode="nearest", prefilter=True
    )


def register_to_common_grid(
    image: np.ndarray,
    mask: np.ndarray,
    source_wcs: WCS,
    common_wcs: WCS,
    common_shape_yx: tuple[int, int],
    *,
    erosion_px: int = EDGE_EROSION_PX,
    extra_invalid: Callable[[slice, np.ndarray, np.ndarray], np.ndarray] | None = None,
    compute_mask: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Resample a native product onto the common grid.

    Pixels that map outside the native array, inside the edge erosion, onto a masked native pixel
    or where ``extra_invalid(rows, source_x, source_y)`` is true are marked invalid (mask True).
    ``compute_mask=False`` resamples only the image (used when a generator-only source is planted
    after the registration mask has been sealed; the mask cannot depend on pixel values).
    """

    height, width = common_shape_yx

    def to_source(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ra, dec = common_wcs.pixel_to_world_values(x, y)
        sx, sy = source_wcs.world_to_pixel_values(ra, dec)
        return sx, sy

    knots_x, knots_y = knot_mapping(to_source, common_shape_yx)
    registered = np.zeros(common_shape_yx, dtype=np.float32)
    invalid = np.zeros(common_shape_yx, dtype=bool) if compute_mask else None
    src_h, src_w = image.shape
    mask_u8 = mask.astype(np.uint8)
    for start in range(0, height, BAND_ROWS):
        rows = slice(start, min(height, start + BAND_ROWS))
        sx = interpolate_band(knots_x, rows, width)
        sy = interpolate_band(knots_y, rows, width)
        registered[rows] = map_coordinates(
            image, [sy, sx], order=1, mode="constant", cval=0.0, prefilter=False
        ).astype(np.float32)
        if not compute_mask:
            continue
        band_invalid = map_coordinates(
            mask_u8, [sy, sx], order=0, mode="constant", cval=1, prefilter=False
        ).astype(bool)
        band_invalid |= (
            (sx < erosion_px)
            | (sx > src_w - 1 - erosion_px)
            | (sy < erosion_px)
            | (sy > src_h - 1 - erosion_px)
        )
        if extra_invalid is not None:
            band_invalid |= extra_invalid(rows, sx, sy)
        invalid[rows] = band_invalid
    return registered, invalid


def hull_inside_band(
    hull_points: np.ndarray, east: np.ndarray, north: np.ndarray, *, tolerance: float = 0.0
) -> np.ndarray:
    """Pixels whose chart offsets lie inside the convex hull of ``hull_points`` (arcsec)."""

    from scipy.spatial import ConvexHull

    hull = ConvexHull(np.asarray(hull_points, dtype=np.float64))
    inside = np.ones(east.shape, dtype=bool)
    for normal_x, normal_y, offset in hull.equations:
        inside &= normal_x * east + normal_y * north + offset <= tolerance
    return inside


# ---------------------------------------------------------------------- qualified-support derivation
def template_halo_footprint() -> np.ndarray:
    side = 2 * TEMPLATE_HALO_PX + 1
    return np.ones((side, side), dtype=bool)


def qualified_pixels(supported: np.ndarray) -> np.ndarray:
    """Pixels a peak search can actually use: usable pixels whose complete template stamp is usable.

    ``supported`` is the leave-one-out validity of one frame (own mask, >= 3 other usable frames,
    finite background). Out-of-array pixels count as unusable, exactly as in the peak search.
    """

    return binary_erosion(
        supported, structure=template_halo_footprint(), border_value=0, iterations=1
    )


def _max_rectangle_in_histogram(heights: np.ndarray) -> tuple[int, int, int]:
    """(area, left, width_cells) of the largest rectangle under a histogram; first max wins."""

    best = (0, 0, 0)
    stack: list[tuple[int, int]] = []  # (start index, height)
    for index, h in enumerate([*heights.tolist(), 0]):
        start = index
        while stack and stack[-1][1] >= h:
            left, height = stack.pop()
            area = height * (index - left)
            if area > best[0]:
                best = (area, left, index - left)
            start = left
        stack.append((start, h))
    return best


def largest_inscribed_rect_px(mask: np.ndarray, cell: int = COARSE_RECT_CELL_PX) -> tuple | None:
    """Largest axis-aligned all-True rectangle as ``(y0, y1, x0, x1)`` (inclusive pixel bounds).

    Works on ``cell`` x ``cell`` blocks that are entirely True, so it is conservative; ties resolve
    to the first rectangle in row-major order.
    """

    height, width = mask.shape
    gh, gw = height // cell, width // cell
    if gh == 0 or gw == 0:
        return None
    grid = mask[: gh * cell, : gw * cell].reshape(gh, cell, gw, cell).all(axis=(1, 3))
    heights = np.zeros(gw, dtype=np.int64)
    best = (0, 0, 0, 0, 0)  # area, bottom_row, left, width, height
    for row in range(gh):
        heights = np.where(grid[row], heights + 1, 0)
        area, left, span = _max_rectangle_in_histogram(heights)
        if area > best[0]:
            best = (area, row, left, span, int(heights[left]))
    if best[0] == 0:
        return None
    _, bottom, left, span, rect_height = best
    # rectangle height is the minimum height over the span
    rect_height = int(heights_min(grid, bottom, left, span))
    y1_cell = bottom
    y0_cell = bottom - rect_height + 1
    return (y0_cell * cell, (y1_cell + 1) * cell - 1, left * cell, (left + span) * cell - 1)


def heights_min(grid: np.ndarray, bottom: int, left: int, span: int) -> int:
    count = 0
    for row in range(bottom, -1, -1):
        if grid[row, left : left + span].all():
            count += 1
        else:
            break
    return count


def rect_all_true(mask: np.ndarray, bounds: tuple[int, int, int, int]) -> bool:
    y0, y1, x0, x1 = bounds
    if y0 < 0 or x0 < 0 or y1 >= mask.shape[0] or x1 >= mask.shape[1] or y1 < y0 or x1 < x0:
        return False
    return bool(mask[y0 : y1 + 1, x0 : x1 + 1].all())


@dataclass(frozen=True)
class QualifiedSupport:
    """Pixel-derived support of one exposure on the common grid, with a certified rectangle.

    ``rect`` is expressed in the common chart (degrees east/north of the common reference) and is
    verified to lie wholly inside ``mask`` (holes included). Nothing outside ``mask`` is claimed.
    """

    mask: np.ndarray
    rect: Rect | None
    rect_pixel_bounds: tuple[int, int, int, int] | None
    rect_certified: bool
    qualified_pixels: int
    total_pixels: int
    mask_sha256: str

    def evidence(self) -> dict[str, Any]:
        return {
            "qualified_pixels": self.qualified_pixels,
            "total_pixels": self.total_pixels,
            "qualified_fraction": self.qualified_pixels / self.total_pixels,
            "rect_deg": self.rect.as_json() if self.rect is not None else None,
            "rect_pixel_bounds": list(self.rect_pixel_bounds) if self.rect_pixel_bounds else None,
            "rect_certified_inside_support": self.rect_certified,
            "mask_sha256": self.mask_sha256,
        }


def mask_digest(mask: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(mask, axis=None).tobytes()).hexdigest()


def pixel_rect_to_chart(
    bounds: tuple[int, int, int, int],
    common_wcs: WCS,
    chart_offsets: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    *,
    margin_px: int = 1,
) -> Rect | None:
    """Inscribed chart rectangle of a pixel rectangle (degrees east/north).

    The pixel rectangle is shrunk by ``margin_px`` and its four edges are sampled; the rectangle is
    inscribed by taking the inner extreme on every side, so curvature of the chart cannot push a
    claimed edge outside the pixel support.
    """

    y0, y1, x0, x1 = bounds
    y0, y1, x0, x1 = y0 + margin_px, y1 - margin_px, x0 + margin_px, x1 - margin_px
    if y1 <= y0 or x1 <= x0:
        return None
    ramp = np.linspace(0.0, 1.0, 33)
    xs = x0 + ramp * (x1 - x0)
    ys = y0 + ramp * (y1 - y0)

    def edge(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ra, dec = common_wcs.pixel_to_world_values(x, y)
        east, north = chart_offsets(np.asarray(ra), np.asarray(dec))
        return np.asarray(east) / 3600.0, np.asarray(north) / 3600.0

    left_e, _ = edge(np.full_like(ys, x0), ys)
    right_e, _ = edge(np.full_like(ys, x1), ys)
    _, bottom_n = edge(xs, np.full_like(xs, y0))
    _, top_n = edge(xs, np.full_like(xs, y1))

    def inner(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
        # Whichever edge lies on the low side contributes its largest value as the lower bound;
        # the other edge contributes its smallest value as the upper bound (inscribed extent).
        low, high = (first, second) if first.mean() <= second.mean() else (second, first)
        return float(np.max(low)), float(np.min(high))

    x_lo, x_hi = inner(left_e, right_e)
    y_lo, y_hi = inner(bottom_n, top_n)
    if not (x_hi > x_lo and y_hi > y_lo):
        return None
    return Rect(x_lo, x_hi, y_lo, y_hi)


def derive_qualified_support(
    supported_frame: np.ndarray,
    common_wcs: WCS,
    chart_offsets: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
) -> QualifiedSupport:
    """Qualified support of one exposure from its leave-one-out validity (see module docstring)."""

    mask = qualified_pixels(supported_frame)
    bounds = largest_inscribed_rect_px(mask)
    rect = None
    certified = False
    if bounds is not None:
        rect = pixel_rect_to_chart(bounds, common_wcs, chart_offsets)
        certified = rect is not None and rect_all_true(mask, bounds)
        if not certified:
            rect = None
    return QualifiedSupport(
        mask=mask,
        rect=rect,
        rect_pixel_bounds=bounds if certified else None,
        rect_certified=certified,
        qualified_pixels=int(mask.sum()),
        total_pixels=int(mask.size),
        mask_sha256=mask_digest(mask),
    )


def require_pixel_derived_support(support: object) -> Rect:
    """The only way a search/null path obtains a support rectangle: a certified ``QualifiedSupport``.

    Raw rectangles (metadata footprints, 512-pixel crops, bounding boxes) are refused.
    """

    if not isinstance(support, QualifiedSupport):
        raise LegacyCropSupportError(
            "search support must be derived from processed pixels (QualifiedSupport); "
            "metadata footprints and fixed crops are not support"
        )
    if support.rect is None or not support.rect_certified:
        raise LegacyCropSupportError("no certified pixel-backed rectangle for this exposure")
    return support.rect
