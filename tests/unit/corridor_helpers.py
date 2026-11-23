"""Synthetic (unrelated, non-acceptance) geometry for the multi-corridor engineering tests."""

from __future__ import annotations

import numpy as np

from indoria.phase06.corridor_set import (
    FamilyGeometry,
    LonLatOffsetChart,
    build_corridor_set,
    engineering_identity,
)

CHART = LonLatOffsetChart(np.radians(120.0), np.radians(-10.0))
IDENTITY = engineering_identity("synthetic-unit-geometry")


def make_geometry(
    indices,
    centers,
    *,
    block_id="ENG-B0",
    sigma=1.0,
    n=256,
    available=None,
    scales=None,
):
    order = sorted(range(len(indices)), key=lambda k: tuple(indices[k]))
    indices = tuple(tuple(indices[k]) for k in order)
    centers = np.asarray(centers, dtype=np.float64)
    if centers.ndim == 2:
        centers = centers[:, None, :]
    centers = centers[order]
    count, slots = centers.shape[:2]
    linear = np.broadcast_to(np.eye(2) * sigma**2, (count, slots, 2, 2)).copy()
    scale = np.ones((count, slots)) if scales is None else np.asarray(scales, float)[order]
    avail = (
        np.ones((count, slots), bool) if available is None else np.asarray(available, bool)[order]
    )
    mode_ids = tuple(f"i:{r:03d}:{c:03d}" for r, c in indices)
    return FamilyGeometry(
        block_id,
        n,
        mode_ids,
        indices,
        centers,
        linear * scale[:, :, None, None] ** 2,
        linear,
        scale,
        avail,
        "e" * 64,
        tuple(f"s{i}" for i in range(slots)),
    )


def strip_geometry(spacing, *, range_count=12, rate_count=2, first=10, slots=1, **kw):
    """Range x rate grid; east grows with range index, north with rate index."""
    indices, centers = [], []
    for r in range(range_count):
        for c in range(rate_count):
            indices.append((first + r, 10 + c))
            row = []
            for s in range(slots):
                row.append((r * spacing + 50.0 * s, c * 100.0 + 20.0 * s))
            centers.append(row)
    return make_geometry(indices, centers, **kw)


def build(geometry, **kw):
    return build_corridor_set(geometry, CHART, identity=IDENTITY, **kw)
