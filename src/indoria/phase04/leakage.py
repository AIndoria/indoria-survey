"""Leakage-connected components and deterministic Phase 04 split assignment."""

from __future__ import annotations

import hashlib
import itertools
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.fft import dctn
from scipy.ndimage import shift as image_shift
from scipy.ndimage import zoom
from scipy.spatial import cKDTree

from indoria.phase04.corpus import canonical_sha256


class LeakageError(ValueError):
    """Invalid identity edges or an unusable leakage graph."""


GROUP_FIELDS = (
    "observing_night",
    "field_id",
    "exposure_ids",
    "window_id",
    "known_object_id",
    "source_identity",
    "augmentation_parent",
    "diagnostic_group",
)


@dataclass(frozen=True)
class SplitResult:
    assignments: dict[str, str]
    components: tuple[tuple[str, ...], ...]
    component_ids: dict[str, str]
    component_hashes: dict[str, str]


class _UnionFind:
    def __init__(self, values: Iterable[str]):
        self.parent = {value: value for value in values}
        self.rank = {value: 0 for value in values}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


def _tokens(sample: Mapping[str, object]) -> set[tuple[str, str]]:
    identity = sample.get("group_keys")
    if not isinstance(identity, Mapping):
        raise LeakageError("sample_group_keys_required")
    tokens: set[tuple[str, str]] = set()
    for field in GROUP_FIELDS:
        value = identity.get(field)
        if value is None or value == "":
            continue
        items = value if isinstance(value, list) else [value]
        for item in items:
            if not isinstance(item, (str, int)) or not str(item):
                raise LeakageError("group_identity_value_invalid")
            tokens.add((field, str(item)))
    value = sample.get("content_sha256")
    if value is not None:
        tokens.add(("exact_content_sha256", str(value)))
    return tokens


def build_components(
    samples: Iterable[Mapping[str, object]],
    *,
    extra_edges: Iterable[tuple[str, str]] = (),
) -> tuple[tuple[str, ...], ...]:
    rows = list(samples)
    ids = [row.get("sample_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in ids):
        raise LeakageError("sample_id_required")
    if len(ids) != len(set(ids)):
        raise LeakageError("duplicate_sample_id")
    ids = list(ids)
    uf = _UnionFind(ids)
    seen: dict[tuple[str, str], str] = {}
    for row in rows:
        sample_id = str(row["sample_id"])
        for token in _tokens(row):
            previous = seen.setdefault(token, sample_id)
            uf.union(previous, sample_id)
    for left, right in extra_edges:
        if left not in uf.parent or right not in uf.parent:
            raise LeakageError("duplicate_edge_references_unknown_sample")
        uf.union(left, right)
    groups: dict[str, list[str]] = defaultdict(list)
    for sample_id in ids:
        groups[uf.find(sample_id)].append(sample_id)
    return tuple(sorted(tuple(sorted(group)) for group in groups.values()))


def split_components(
    samples: Iterable[Mapping[str, object]],
    *,
    exposed_sample_ids: Iterable[str] = (),
    diagnostic_sample_ids: Iterable[str] = (),
    extra_edges: Iterable[tuple[str, str]] = (),
) -> SplitResult:
    rows = list(samples)
    components = build_components(rows, extra_edges=extra_edges)
    exposed = set(exposed_sample_ids)
    diagnostic = set(diagnostic_sample_ids)
    all_ids = {str(row["sample_id"]) for row in rows}
    exposed.update(
        str(row["sample_id"])
        for row in rows
        if row.get("exposed_status") is True or row.get("diagnostic_only") is True
    )
    if not exposed <= all_ids or not diagnostic <= all_ids:
        raise LeakageError("exclusion_references_unknown_sample")
    assignments: dict[str, str] = {}
    component_ids: dict[str, str] = {}
    hashes: dict[str, str] = {}
    for component in components:
        component_key = "\n".join(component)
        digest = hashlib.sha256((component_key + "|phase04-split-v1").encode("utf-8")).hexdigest()
        hashes[component_key] = digest
        for sample_id in component:
            component_ids[sample_id] = digest
        if exposed.intersection(component) or diagnostic.intersection(component):
            split = "diagnostic_only"
        else:
            fraction = int(digest, 16) / 2**256
            split = "train" if fraction < 0.6 else "validation" if fraction < 0.8 else "test"
        for sample_id in component:
            assignments[sample_id] = split
    return SplitResult(assignments, components, component_ids, hashes)


def exposed_sample_ids_from_context(
    samples: Iterable[Mapping[str, object]],
    *,
    exposed_nights: Iterable[str],
    exposed_fields: Iterable[str | int],
    exposed_exposures: Iterable[str],
    exposed_windows: Iterable[str],
    exposed_objects: Iterable[str | int],
) -> set[str]:
    """Identify samples touching frozen Phase 02/03 exposure components."""
    nights = {str(item) for item in exposed_nights}
    fields = {str(item) for item in exposed_fields}
    exposures = {str(item) for item in exposed_exposures}
    windows = {str(item) for item in exposed_windows}
    objects = {str(item) for item in exposed_objects}
    result = set()
    for sample in samples:
        sample_id = sample.get("sample_id")
        keys = sample.get("group_keys")
        if not isinstance(sample_id, str) or not isinstance(keys, Mapping):
            raise LeakageError("sample_identity_keys_required_for_exposure_check")

        if (
            _group_values(keys, "observing_night") & nights
            or _group_values(keys, "field_id") & fields
            or _group_values(keys, "exposure_ids") & exposures
            or _group_values(keys, "window_id") & windows
            or _group_values(keys, "known_object_id") & objects
            or sample.get("exposed_status") is True
            or sample.get("diagnostic_only") is True
        ):
            result.add(sample_id)
    return result


def _group_values(keys: Mapping[str, object], key: str) -> set[str]:
    value = keys.get(key)
    if value is None or value == "":
        return set()
    items = value if isinstance(value, list) else [value]
    return {str(item) for item in items}


def make_split_manifest(
    samples: Iterable[Mapping[str, object]],
    *,
    exposed_sample_ids: Iterable[str] = (),
    diagnostic_sample_ids: Iterable[str] = (),
    extra_edges: Iterable[tuple[str, str]] = (),
) -> dict[str, object]:
    """Build a deterministic, replayable record of components and assignments."""
    rows = list(samples)
    edge_set: set[tuple[str, str]] = set(cross_epoch_source_edges(rows))
    for edge in extra_edges:
        if not isinstance(edge, (tuple, list)) or len(edge) != 2:
            raise LeakageError("duplicate_edge_shape_invalid")
        left, right = edge
        if not isinstance(left, str) or not left or not isinstance(right, str) or not right:
            raise LeakageError("duplicate_edge_identity_invalid")
        if left == right:
            raise LeakageError("duplicate_edge_self_reference")
        edge_set.add(tuple(sorted((left, right))))
    edges = sorted(edge_set)
    exposed_ids = sorted(set(exposed_sample_ids))
    diagnostic_ids = sorted(set(diagnostic_sample_ids))
    result = split_components(
        rows,
        exposed_sample_ids=exposed_ids,
        diagnostic_sample_ids=diagnostic_ids,
        extra_edges=edges,
    )
    payload: dict[str, object] = {
        "schema_name": "phase04_split_manifest",
        "schema_version": 1,
        "split_rule": "phase04-split-v1",
        "component_count": len(result.components),
        "components": [list(component) for component in result.components],
        "component_ids": dict(sorted(result.component_ids.items())),
        "component_hashes": dict(sorted(result.component_hashes.items())),
        "sample_assignments": dict(sorted(result.assignments.items())),
        "extra_edges": [list(edge) for edge in edges],
        "explicit_exposed_sample_ids": exposed_ids,
        "explicit_diagnostic_sample_ids": diagnostic_ids,
    }
    return {**payload, "record_sha256": canonical_sha256(payload)}


def verify_split_manifest(
    samples: Iterable[Mapping[str, object]], manifest: Mapping[str, object]
) -> None:
    """Recompute the frozen split graph and fail closed on any changed edge."""
    if manifest.get("schema_name") != "phase04_split_manifest":
        raise LeakageError("split_manifest_schema_invalid")
    edges = manifest.get("extra_edges")
    if not isinstance(edges, list) or any(
        not isinstance(edge, list)
        or len(edge) != 2
        or not all(isinstance(item, str) for item in edge)
        for edge in edges
    ):
        raise LeakageError("split_manifest_edges_invalid")
    exposed_ids = manifest.get("explicit_exposed_sample_ids")
    diagnostic_ids = manifest.get("explicit_diagnostic_sample_ids")
    if not isinstance(exposed_ids, list) or not all(isinstance(item, str) for item in exposed_ids):
        raise LeakageError("split_manifest_exposed_ids_invalid")
    if not isinstance(diagnostic_ids, list) or not all(
        isinstance(item, str) for item in diagnostic_ids
    ):
        raise LeakageError("split_manifest_diagnostic_ids_invalid")
    expected = make_split_manifest(
        samples,
        exposed_sample_ids=exposed_ids,
        diagnostic_sample_ids=diagnostic_ids,
        extra_edges=[tuple(edge) for edge in edges],
    )
    if dict(manifest) != expected:
        raise LeakageError("split_manifest_replay_mismatch")


def perceptual_hash_64(image: np.ndarray, mask: np.ndarray | None = None) -> str:
    """Return a deterministic 64-bit low-frequency DCT hash for candidate search."""
    array = np.asarray(image, dtype=np.float64)
    if array.ndim != 2 or not array.size or not np.all(np.isfinite(array)):
        raise LeakageError("perceptual_hash_requires_finite_2d_image")
    if mask is not None:
        invalid = np.asarray(mask, dtype=bool)
        if invalid.shape != array.shape:
            raise LeakageError("perceptual_hash_mask_shape_mismatch")
        valid = ~invalid
        if not np.any(valid):
            raise LeakageError("perceptual_hash_no_valid_pixels")
        array = np.where(valid, array, np.median(array[valid]))
    reduced = zoom(array, (32 / array.shape[0], 32 / array.shape[1]), order=1, prefilter=False)
    coeff = dctn(reduced, type=2, norm="ortho")[:8, :8]
    flat = coeff.ravel()
    median = float(np.median(flat[1:]))
    bits = [int(value >= median) for value in flat]
    return f"{sum(bit << index for index, bit in enumerate(bits)):016x}"


def hamming_distance(left: str, right: str) -> int:
    if len(left) != 16 or len(right) != 16:
        raise LeakageError("perceptual_hash_must_be_64_bit_hex")
    try:
        return (int(left, 16) ^ int(right, 16)).bit_count()
    except ValueError as error:
        raise LeakageError("perceptual_hash_invalid_hex") from error


def content_sha256(science: np.ndarray, mask: np.ndarray) -> str:
    science_array = np.ascontiguousarray(np.asarray(science))
    mask_array = np.ascontiguousarray(np.asarray(mask, dtype=np.bool_))
    if science_array.ndim != 2 or mask_array.shape != science_array.shape:
        raise LeakageError("content_hash_channel_shape_mismatch")
    header = f"{science_array.dtype.str}|{science_array.shape}|bool|{mask_array.shape}".encode()
    return hashlib.sha256(header + science_array.tobytes() + mask_array.tobytes()).hexdigest()


def normalized_shift_correlation(
    first: np.ndarray,
    second: np.ndarray,
    first_mask: np.ndarray | None = None,
    second_mask: np.ndarray | None = None,
) -> float:
    """Max valid-overlap Pearson correlation under integer shifts of one pixel."""
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    if (
        a.ndim != 2
        or b.shape != a.shape
        or not np.all(np.isfinite(a))
        or not np.all(np.isfinite(b))
    ):
        raise LeakageError("duplicate_confirmation_requires_equal_finite_images")
    ma = np.zeros(a.shape, dtype=bool) if first_mask is None else np.asarray(first_mask, dtype=bool)
    mb = (
        np.zeros(b.shape, dtype=bool)
        if second_mask is None
        else np.asarray(second_mask, dtype=bool)
    )
    if ma.shape != a.shape or mb.shape != a.shape:
        raise LeakageError("duplicate_confirmation_mask_shape_mismatch")
    best = -1.0
    for dy, dx in itertools.product((-1, 0, 1), repeat=2):
        shifted = image_shift(
            b, shift=(dy, dx), order=0, mode="constant", cval=0.0, prefilter=False
        )
        shifted_mask = image_shift(
            mb.astype(np.uint8), shift=(dy, dx), order=0, mode="constant", cval=1, prefilter=False
        ).astype(bool)
        overlap = ~(ma | shifted_mask)
        if int(overlap.sum()) < max(16, int(0.75 * a.size)):
            continue
        x, y = a[overlap], shifted[overlap]
        x = x - x.mean()
        y = y - y.mean()
        denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
        if denominator == 0:
            correlation = 1.0 if np.array_equal(x, y) else 0.0
        else:
            correlation = float(np.dot(x, y) / denominator)
        best = max(best, correlation)
    return best


def near_duplicate_pairs(
    records: Iterable[Mapping[str, object]],
    *,
    hamming_limit: int = 4,
    correlation_min: float = 0.98,
) -> list[tuple[str, str, float]]:
    """Use pHash candidates, then deterministic pixel confirmation."""
    rows = list(records)
    sample_ids = [row.get("sample_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in sample_ids):
        raise LeakageError("duplicate_record_missing_identity_or_pixels")
    if len(sample_ids) != len(set(sample_ids)):
        raise LeakageError("duplicate_record_sample_id_repeated")
    buckets: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        sample_id = row.get("sample_id")
        image = row.get("science")
        mask = row.get("mask")
        if not isinstance(sample_id, str) or image is None or mask is None:
            raise LeakageError("duplicate_record_missing_identity_or_pixels")
        buckets[perceptual_hash_64(np.asarray(image), np.asarray(mask))].append(row)
    by_id = sorted(
        (row for bucket in buckets.values() for row in bucket),
        key=lambda item: str(item["sample_id"]),
    )
    hashes = {
        str(row["sample_id"]): perceptual_hash_64(
            np.asarray(row["science"]), np.asarray(row["mask"])
        )
        for row in by_id
    }
    # Five non-overlapping bands make candidate search complete for Hamming
    # distance <=4: at least one band must be identical when at most four bits
    # differ. This avoids scanning all O(N^2) sample pairs.
    band_widths = (13, 13, 13, 13, 12)
    offsets = []
    offset = 0
    for width in band_widths:
        offsets.append((offset, width))
        offset += width
    by_id_row = {str(row["sample_id"]): row for row in by_id}
    candidate_ids: set[tuple[str, str]] = set()
    band_maps: list[dict[int, list[str]]] = [defaultdict(list) for _ in band_widths]
    for sample_id, hash_hex in hashes.items():
        value = int(hash_hex, 16)
        for index, (shift, width) in enumerate(offsets):
            band_maps[index][(value >> shift) & ((1 << width) - 1)].append(sample_id)
    for band_map in band_maps:
        for ids in band_map.values():
            ordered = sorted(ids)
            candidate_ids.update(itertools.combinations(ordered, 2))
    pairs: list[tuple[str, str, float]] = []
    for left_id, right_id in sorted(candidate_ids):
        if hamming_distance(hashes[left_id], hashes[right_id]) > hamming_limit:
            continue
        left, right = by_id_row[left_id], by_id_row[right_id]
        correlation = normalized_shift_correlation(
            np.asarray(left["science"]),
            np.asarray(right["science"]),
            np.asarray(left["mask"]),
            np.asarray(right["mask"]),
        )
        if correlation >= correlation_min:
            pairs.append((left_id, right_id, correlation))
    return pairs


def cross_epoch_source_edges(
    samples: Iterable[Mapping[str, object]], *, tolerance_arcsec: float = 1.0
) -> list[tuple[str, str]]:
    """Connect measured sky positions within the PlanDoc's one-arcsecond rule.

    A sample may provide ``group_keys.source_position_icrs_deg`` as a mapping
    with ``ra_deg`` and ``dec_deg``. Pairs that share an exposure are skipped;
    callers should separately connect same-exposure duplicates by source or
    pixel identity. Spherical unit vectors make RA wrap and polar geometry
    deterministic without special-case longitude arithmetic.
    """
    if not np.isfinite(tolerance_arcsec) or tolerance_arcsec <= 0:
        raise LeakageError("source_match_tolerance_invalid")
    rows = list(samples)
    ids: list[str] = []
    vectors: list[tuple[float, float, float]] = []
    exposure_sets: list[set[str]] = []
    for row in rows:
        sample_id = row.get("sample_id")
        keys = row.get("group_keys")
        if not isinstance(sample_id, str) or not sample_id or not isinstance(keys, Mapping):
            raise LeakageError("source_match_sample_identity_invalid")
        position = keys.get("source_position_icrs_deg")
        if position is None:
            continue
        if not isinstance(position, Mapping):
            raise LeakageError("source_match_position_invalid")
        try:
            ra = float(position["ra_deg"])
            dec = float(position["dec_deg"])
        except (KeyError, TypeError, ValueError) as error:
            raise LeakageError("source_match_position_invalid") from error
        if not np.isfinite(ra) or not np.isfinite(dec) or not 0 <= ra < 360 or not -90 <= dec <= 90:
            raise LeakageError("source_match_position_out_of_range")
        ra_rad, dec_rad = np.deg2rad(ra), np.deg2rad(dec)
        ids.append(sample_id)
        vectors.append(
            (
                float(np.cos(dec_rad) * np.cos(ra_rad)),
                float(np.cos(dec_rad) * np.sin(ra_rad)),
                float(np.sin(dec_rad)),
            )
        )
        raw_exposures = keys.get("exposure_ids", [])
        exposure_items = raw_exposures if isinstance(raw_exposures, list) else [raw_exposures]
        if any(not isinstance(item, (str, int)) or not str(item) for item in exposure_items):
            raise LeakageError("source_match_exposure_identity_invalid")
        exposure_sets.append({str(item) for item in exposure_items})
    if len(ids) != len(set(ids)):
        raise LeakageError("source_match_sample_id_repeated")
    if len(ids) < 2:
        return []
    angular_radians = np.deg2rad(tolerance_arcsec / 3600.0)
    chord_radius = 2.0 * np.sin(angular_radians / 2.0)
    candidate_pairs = cKDTree(np.asarray(vectors)).query_pairs(chord_radius, output_type="set")
    accepted = []
    for left_index, right_index in candidate_pairs:
        if exposure_sets[left_index] & exposure_sets[right_index]:
            continue
        accepted.append(tuple(sorted((ids[left_index], ids[right_index]))))
    return sorted(set(accepted))
