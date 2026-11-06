from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from time import monotonic

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree

from indoria.errors import CapacityError
from indoria.motion.extract import Detection


@dataclass(frozen=True)
class Tracklet:
    member_ids: tuple[str, ...]
    epoch_tai_mjd: float
    origin_ra_deg: float
    origin_dec_deg: float
    position_arcsec: tuple[float, float]
    velocity_arcsec_min: tuple[float, float]
    parameter_covariance: tuple[tuple[float, ...], ...]
    residuals_arcsec: tuple[tuple[float, float], ...]
    chi2: float
    dof: int
    speed_arcsec_min: float
    pa_deg_east_of_north: float
    flags: tuple[str, ...] = ()
    conflict_group: str | None = None
    member_times_tai_mjd: tuple[float, ...] = ()
    member_sky_coordinates_deg: tuple[tuple[float, float], ...] = ()
    reduced_chi2: float = 0.0
    speed_snr: float = 0.0
    rank: int = 0


def tangent_xy(ra_deg: np.ndarray, dec_deg: np.ndarray, ra0: float, dec0: float) -> np.ndarray:
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    a0, d0 = np.deg2rad(ra0), np.deg2rad(dec0)
    vec = np.stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)), axis=-1)
    origin = np.array([np.cos(d0) * np.cos(a0), np.cos(d0) * np.sin(a0), np.sin(d0)])
    east = np.array([-np.sin(a0), np.cos(a0), 0.0])
    north = np.array([-np.sin(d0) * np.cos(a0), -np.sin(d0) * np.sin(a0), np.cos(d0)])
    den = vec @ origin
    if np.any(den <= 0):
        raise ValueError("coordinate outside gnomonic hemisphere")
    angular_radius = np.arccos(np.clip(den, -1, 1))
    if np.any(angular_radius > np.deg2rad(0.25)):
        raise ValueError("coordinate outside Phase 02 tangent-plane radius")
    return np.stack((vec @ east / den, vec @ north / den), axis=-1) * u.rad.to(u.arcsec)


def tangent_to_sky(xy_arcsec: np.ndarray, ra0: float, dec0: float) -> tuple[np.ndarray, np.ndarray]:
    """Inverse gnomonic projection, returning ICRS RA/Dec degrees."""
    xy = np.asarray(xy_arcsec, dtype=float) / u.rad.to(u.arcsec)
    a0, d0 = np.deg2rad(ra0), np.deg2rad(dec0)
    origin = np.array([np.cos(d0) * np.cos(a0), np.cos(d0) * np.sin(a0), np.sin(d0)])
    east = np.array([-np.sin(a0), np.cos(a0), 0.0])
    north = np.array([-np.sin(d0) * np.cos(a0), -np.sin(d0) * np.sin(a0), np.cos(d0)])
    vectors = origin + xy[..., 0, None] * east + xy[..., 1, None] * north
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    ra = np.rad2deg(np.arctan2(vectors[..., 1], vectors[..., 0])) % 360
    dec = np.rad2deg(np.arcsin(np.clip(vectors[..., 2], -1, 1)))
    return ra, dec


def fit_tracklet(members: list[Detection]) -> Tracklet:
    if len(members) < 4 or len({m.exposure_id for m in members}) != len(members):
        raise ValueError("tracklet requires four distinct exposures")
    ordered = sorted(members, key=lambda m: (m.time_tai_mjd, m.detection_id))
    times = np.array([m.time_tai_mjd for m in ordered])
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must increase")
    epoch = float(np.mean(times))
    tau = (times - epoch) * 1440.0
    origin = SkyCoord(ordered[0].ra_deg, ordered[0].dec_deg, unit="deg")
    xy = tangent_xy(
        np.array([m.ra_deg for m in ordered]),
        np.array([m.dec_deg for m in ordered]),
        origin.ra.deg,
        origin.dec.deg,
    )
    covs = [np.asarray(m.covariance_arcsec2, dtype=float) for m in ordered]
    design = np.zeros((2 * len(ordered), 4))
    values = xy.reshape(-1)
    for i, t in enumerate(tau):
        design[2 * i, 0] = 1
        design[2 * i, 2] = t
        design[2 * i + 1, 1] = 1
        design[2 * i + 1, 3] = t
    whitened_a = []
    whitened_y = []
    for i, cov in enumerate(covs):
        if (
            cov.shape != (2, 2)
            or not np.all(np.isfinite(cov))
            or np.min(np.linalg.eigvalsh(cov)) <= 0
        ):
            raise ValueError("invalid positional covariance")
        L = np.linalg.cholesky(cov)
        whitened_a.append(np.linalg.solve(L, design[2 * i : 2 * i + 2]))
        whitened_y.append(np.linalg.solve(L, values[2 * i : 2 * i + 2]))
    A = np.vstack(whitened_a)
    y = np.concatenate(whitened_y)
    qmat, rmat = np.linalg.qr(A, mode="reduced")
    if np.linalg.matrix_rank(rmat) != 4:
        raise ValueError("singular motion fit")
    params = np.linalg.solve(rmat, qmat.T @ y)
    residual = values - design @ params
    chi2 = float(
        sum(
            residual[2 * i : 2 * i + 2] @ np.linalg.solve(covs[i], residual[2 * i : 2 * i + 2])
            for i in range(len(ordered))
        )
    )
    dof = 2 * len(ordered) - 4
    r_inverse = np.linalg.solve(rmat, np.eye(4))
    pcov = r_inverse @ r_inverse.T
    speed = float(np.hypot(params[2], params[3]))
    pa = float(np.degrees(np.arctan2(params[2], params[3])) % 360)
    return Tracklet(
        tuple(m.detection_id for m in ordered),
        epoch,
        origin.ra.deg,
        origin.dec.deg,
        (float(params[0]), float(params[1])),
        (float(params[2]), float(params[3])),
        tuple(map(tuple, pcov.tolist())),
        tuple(map(tuple, residual.reshape(-1, 2).tolist())),
        chi2,
        dof,
        speed,
        pa,
        (),
        None,
        tuple(float(m.time_tai_mjd) for m in ordered),
        tuple((float(m.ra_deg), float(m.dec_deg)) for m in ordered),
        chi2 / dof if dof else float("inf"),
        float(speed / np.sqrt(max(np.linalg.eigvalsh(pcov[2:, 2:]).max(), 1e-30))),
    )


def suppress_stationary(detections: list[Detection]) -> tuple[set[str], list[dict], list[dict]]:
    """Flag repeated constant-position detections using mutual nearest matches."""
    if not detections:
        return set(), [], []
    center = np.mean(_unit_vectors(detections), axis=0)
    norm = float(np.linalg.norm(center))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("stationary group has no finite spherical center")
    center /= norm
    ra0 = float(np.rad2deg(np.arctan2(center[1], center[0])) % 360)
    dec0 = float(np.rad2deg(np.arcsin(np.clip(center[2], -1, 1))))
    xy = tangent_xy(
        np.array([d.ra_deg for d in detections]),
        np.array([d.dec_deg for d in detections]),
        ra0,
        dec0,
    )
    pos = {d.detection_id: xy[i] for i, d in enumerate(detections)}
    lookup = {d.detection_id: d for d in detections}
    by_exp: dict[str, list[Detection]] = {}
    for d in detections:
        by_exp.setdefault(d.exposure_id, []).append(d)
    exps = sorted(by_exp, key=lambda e: min(d.time_tai_mjd for d in by_exp[e]))
    edges = {d.detection_id: set() for d in detections}
    ambiguous_matches = []
    ambiguous_ids: set[str] = set()
    for ea, eb in combinations(exps, 2):
        a, b = by_exp[ea], by_exp[eb]
        points_a = np.array([pos[x.detection_id] for x in a])
        points_b = np.array([pos[x.detection_id] for x in b])
        tree_a = cKDTree(points_a)
        tree_b = cKDTree(points_b)
        neighbors_a = tree_b.query_ball_point(points_a, 1.0)
        neighbors_b = tree_a.query_ball_point(points_b, 1.0)
        nearest_a = {}
        nearest_b = {}
        for i, neighbors in enumerate(neighbors_a):
            ranked = sorted(
                (float(np.linalg.norm(points_a[i] - points_b[j])), j) for j in neighbors
            )
            if not ranked:
                continue
            tied = [j for distance, j in ranked if distance - ranked[0][0] <= 0.1]
            if len(tied) > 1:
                ids = sorted([a[i].detection_id, *[b[j].detection_id for j in tied]])
                ambiguous_matches.append(
                    {
                        "exposure_ids": [ea, eb],
                        "detection_ids": ids,
                        "reason": "nearest_neighbors_within_0.1_arcsec",
                    }
                )
                ambiguous_ids.update(ids)
            else:
                nearest_a[i] = ranked[0][1]
        for j, neighbors in enumerate(neighbors_b):
            ranked = sorted(
                (float(np.linalg.norm(points_b[j] - points_a[i])), i) for i in neighbors
            )
            if not ranked:
                continue
            tied = [i for distance, i in ranked if distance - ranked[0][0] <= 0.1]
            if len(tied) > 1:
                ids = sorted([b[j].detection_id, *[a[i].detection_id for i in tied]])
                ambiguous_matches.append(
                    {
                        "exposure_ids": [ea, eb],
                        "detection_ids": ids,
                        "reason": "nearest_neighbors_within_0.1_arcsec",
                    }
                )
                ambiguous_ids.update(ids)
            else:
                nearest_b[j] = ranked[0][1]
        for i, j in nearest_a.items():
            x, y = a[i].detection_id, b[j].detection_id
            if x not in ambiguous_ids and y not in ambiguous_ids and nearest_b.get(j) == i:
                edges[x].add(y)
                edges[y].add(x)
    groups = []
    flagged = set()
    visited = set()
    for seed in sorted(edges):
        if seed in visited:
            continue
        component = {seed}
        stack = [seed]
        while stack:
            cur = stack.pop()
            for nxt in edges[cur] - component:
                component.add(nxt)
                stack.append(nxt)
        visited |= component
        center = pos[seed]
        component = {x for x in component if np.linalg.norm(pos[x] - center) <= 1.0}
        frame_ids = {}
        for key in sorted(component):
            frame_ids.setdefault(lookup[key].exposure_id, key)
        ids = sorted(frame_ids.values())
        members = [lookup[x] for x in ids]
        if (
            len(members) < 3
            or (max(x.time_tai_mjd for x in members) - min(x.time_tai_mjd for x in members)) * 1440
            < 20
        ):
            continue
        covs = [np.asarray(x.covariance_arcsec2, dtype=float) for x in members]
        precision = [np.linalg.solve(c, np.eye(2)) for c in covs]
        total = sum(precision)
        cov = np.linalg.solve(total, np.eye(2))
        values = np.array([pos[x.detection_id] for x in members])
        mean = cov @ sum((p @ v for p, v in zip(precision, values, strict=True)), start=np.zeros(2))
        residual = values - mean
        chi2 = float(sum(r @ p @ r for r, p in zip(residual, precision, strict=True)))
        mahalanobis = [float(r @ p @ r) for r, p in zip(residual, precision, strict=True)]
        if (
            chi2 / (2 * len(members) - 2) <= 3
            and max(np.linalg.norm(residual, axis=1)) <= 1
            and max(mahalanobis) <= 9
        ):
            flagged.update(ids)
            groups.append(
                {
                    "member_ids": ids,
                    "mean_arcsec": mean.tolist(),
                    "covariance_arcsec2": cov.tolist(),
                    "chi2": chi2,
                    "dof": 2 * len(members) - 2,
                }
            )
    unique = {
        (tuple(x["exposure_ids"]), tuple(x["detection_ids"]), x["reason"]): x
        for x in ambiguous_matches
    }
    return flagged, groups, [unique[k] for k in sorted(unique)]


@dataclass(frozen=True)
class LinkResult:
    tracklets: tuple[Tracklet, ...]
    discarded_subsets: tuple[dict, ...]
    duplicate_member_sets: int
    seed_pairs: int
    active_hypotheses: int
    final_hypotheses: int
    conflict_groups: int
    raw_candidate_pairs: int = 0
    exact_admissible_seed_pairs: int = 0
    root_impossible_seeds: int = 0
    root_viable_seeds: int = 0
    linker_elapsed_seconds: float = 0.0
    peak_rss_bytes: int | None = None

    @property
    def visited_hypothesis_nodes(self) -> int:
        """Cumulative recursive states visited (legacy field name is retained)."""
        return self.active_hypotheses


def deduplicate_detections(
    detections: list[Detection], *, tolerance_px: float = 0.1
) -> tuple[list[Detection], list[dict]]:
    """Reject duplicate IDs and flag distinct coincident candidates per exposure."""
    ids = [d.detection_id for d in detections]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate_detection_id")
    by_exp: dict[str, list[Detection]] = {}
    for item in detections:
        by_exp.setdefault(item.exposure_id, []).append(item)
    duplicates: list[dict] = []
    removed: set[str] = set()
    for exp_id, items in by_exp.items():
        for i, a in enumerate(items):
            if a.detection_id in removed:
                continue
            for b in items[i + 1 :]:
                if np.hypot(a.x - b.x, a.y - b.y) <= tolerance_px:
                    keep, drop = (
                        (a, b) if (a.snr, a.detection_id) >= (b.snr, b.detection_id) else (b, a)
                    )
                    removed.add(drop.detection_id)
                    duplicates.append(
                        {
                            "exposure_id": exp_id,
                            "kept_id": keep.detection_id,
                            "duplicate_id": drop.detection_id,
                            "separation_px": float(np.hypot(a.x - b.x, a.y - b.y)),
                        }
                    )
    return [d for d in detections if d.detection_id not in removed], duplicates


def _unit_vectors(detections: list[Detection]) -> np.ndarray:
    ra, dec = (
        np.deg2rad([x.ra_deg for x in detections]),
        np.deg2rad([x.dec_deg for x in detections]),
    )
    return np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))


def _bounded_link_result_impl(
    detections: list[Detection],
    *,
    min_speed: float = 0.3,
    max_speed: float = 30.0,
    max_chi2_reduced: float = 3.0,
    max_hypotheses: int = 100_000,
    max_seed_pairs: int = 200_000,
    max_final_hypotheses: int = 10_000,
    deadline_seconds: float = 600.0,
) -> LinkResult:
    """Bounded uncertainty-aware enumeration with explicit conflict retention."""
    source, duplicate_flags = deduplicate_detections([d for d in detections if d.eligible])
    by_exp: dict[str, list[Detection]] = {}
    for detection in source:
        by_exp.setdefault(detection.exposure_id, []).append(detection)
    exps = sorted(by_exp, key=lambda e: (min(x.time_tai_mjd for x in by_exp[e]), e))
    if any(len(v) > 20_000 for v in by_exp.values()):
        raise CapacityError("linking_capacity_exceeded:detections_per_exposure")
    all_detections = [d for exp in exps for d in by_exp[exp]]
    vector_by_exp = {exp: _unit_vectors(by_exp[exp]) for exp in exps}
    tree_by_exp = {exp: cKDTree(vector_by_exp[exp]) for exp in exps}
    max_eigen_by_exp = {
        exp: np.asarray(
            [
                np.linalg.eigvalsh(np.asarray(d.covariance_arcsec2, dtype=float)).max()
                for d in by_exp[exp]
            ]
        )
        for exp in exps
    }
    max_covariance_eigenvalue = (
        max(
            float(np.linalg.eigvalsh(np.asarray(d.covariance_arcsec2)).max())
            for d in all_detections
        )
        if all_detections
        else 0.0
    )
    fits: dict[tuple[str, ...], Tracklet] = {}
    examined_seeds = 0
    active = 0
    raw_candidate_pairs = 0
    exact_admissible_seeds = 0
    root_impossible_seeds = 0
    viable_seeds = 0
    start_clock = monotonic()

    def rss_high_water_bytes() -> int | None:
        try:
            import resource

            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # Linux reports KiB; macOS reports bytes.
            return int(value * 1024 if value < 10**10 else value)
        except (ImportError, OSError, ValueError):
            return None

    def capacity(reason: str) -> CapacityError:
        error = CapacityError(f"linking_capacity_exceeded:{reason}")
        error.diagnostics = {
            "raw_candidate_pairs": raw_candidate_pairs,
            "exact_admissible_seed_pairs": exact_admissible_seeds,
            "root_impossible_seeds": root_impossible_seeds,
            "root_viable_seeds": viable_seeds,
            "visited_hypothesis_nodes": active,
            "final_hypotheses": len(fits),
            "linker_elapsed_seconds": monotonic() - start_clock,
            "peak_rss_bytes": rss_high_water_bytes(),
            "failure_category": reason,
        }
        return error

    arcsec_per_radian = u.rad.to(u.arcsec)
    for i, j in combinations(range(len(exps)), 2):
        exp_first, exp_second = exps[i], exps[j]
        dt_min = (
            min(x.time_tai_mjd for x in by_exp[exp_second])
            - min(x.time_tai_mjd for x in by_exp[exp_first])
        ) * 1440
        if not 10 <= dt_min <= 120:
            continue
        first_vectors, second_vectors = vector_by_exp[exp_first], vector_by_exp[exp_second]
        chord = np.linalg.norm(first_vectors[:, None, :] - second_vectors[None, :, :], axis=2)
        angular_arcsec = 2 * np.arcsin(np.clip(chord / 2, 0, 1)) * arcsec_per_radian
        approximate_speed = angular_arcsec / dt_min
        sigma_upper = (
            np.sqrt(max_eigen_by_exp[exp_first][:, None] + max_eigen_by_exp[exp_second][None, :])
            / dt_min
        )
        # The prefilter is an upper-bound envelope; each retained pair receives
        # the exact gnomonic displacement and covariance test below.
        plausible = (approximate_speed + 3 * sigma_upper + 0.01 >= min_speed) & (
            approximate_speed - 3 * sigma_upper - 0.01 <= max_speed
        )
        raw_candidate_pairs += int(plausible.size)
        candidate_indices = np.argwhere(plausible)
        for first_index, second_index in candidate_indices:
            if monotonic() - start_clock > deadline_seconds:
                raise capacity("deadline")
            first = by_exp[exp_first][int(first_index)]
            second = by_exp[exp_second][int(second_index)]
            origin_ra, origin_dec = first.ra_deg, first.dec_deg
            try:
                seed_xy = tangent_xy(
                    np.array([first.ra_deg, second.ra_deg]),
                    np.array([first.dec_deg, second.dec_deg]),
                    origin_ra,
                    origin_dec,
                )
            except ValueError:
                # This pair lies outside the declared local tangent-plane domain.
                continue
            velocity = (seed_xy[1] - seed_xy[0]) / dt_min
            speed = float(np.linalg.norm(velocity))
            seed_sigma = (
                np.sqrt(
                    max(
                        np.linalg.eigvalsh(
                            np.asarray(first.covariance_arcsec2)
                            + np.asarray(second.covariance_arcsec2)
                        )
                    )
                )
                / dt_min
            )
            if speed + 3 * seed_sigma < min_speed or speed - 3 * seed_sigma > max_speed:
                continue
            exact_admissible_seeds += 1
            selected = [first, second]
            misses = 0

            # Prediction depends only on this seed and the target exposure. Keep
            # every compatible option; recursion must not repeat sky/KD/covariance work.
            option_sets: dict[str, tuple[tuple[float, str, Detection], ...]] = {}
            for exp_id in exps[i + 1 :]:
                if monotonic() - start_clock > deadline_seconds:
                    raise capacity("deadline")
                if exp_id == exp_second:
                    continue
                epoch = float(np.mean([x.time_tai_mjd for x in by_exp[exp_id]]))
                predicted = seed_xy[0] + velocity * ((epoch - first.time_tai_mjd) * 1440)
                p_ra, p_dec = tangent_to_sky(predicted, origin_ra, origin_dec)
                seed_cov = np.asarray(first.covariance_arcsec2) + (
                    (epoch - first.time_tai_mjd) * 1440 / dt_min
                ) ** 2 * (
                    np.asarray(first.covariance_arcsec2) + np.asarray(second.covariance_arcsec2)
                )
                query_cov = seed_cov + np.eye(2) * max_covariance_eigenvalue
                radius = max(3 * np.sqrt(max(np.linalg.eigvalsh(query_cov))), 1.5)
                chord = 2 * np.sin(np.deg2rad(radius / 3600) / 2)
                possible = tree_by_exp[exp_id].query_ball_point(
                    np.array(
                        [
                            np.cos(np.deg2rad(p_dec)) * np.cos(np.deg2rad(p_ra)),
                            np.cos(np.deg2rad(p_dec)) * np.sin(np.deg2rad(p_ra)),
                            np.sin(np.deg2rad(p_dec)),
                        ]
                    ),
                    chord,
                )
                options = []
                for option_index, index in enumerate(possible):
                    if option_index % 256 == 0 and monotonic() - start_clock > deadline_seconds:
                        raise capacity("deadline")
                    candidate = by_exp[exp_id][index]
                    try:
                        point = tangent_xy(
                            np.array([candidate.ra_deg]),
                            np.array([candidate.dec_deg]),
                            origin_ra,
                            origin_dec,
                        )[0]
                    except ValueError:
                        continue
                    delta = point - predicted
                    cov = seed_cov + np.asarray(candidate.covariance_arcsec2)
                    try:
                        mahal = float(delta @ np.linalg.solve(cov, delta))
                    except np.linalg.LinAlgError:
                        continue
                    if (
                        np.linalg.norm(delta)
                        <= max(1.5, 3 * np.sqrt(np.linalg.eigvalsh(cov).max()))
                        and mahal <= 12.25
                    ):
                        options.append((mahal, candidate.detection_id, candidate))
                option_sets[exp_id] = tuple(sorted(options, key=lambda x: (x[0], x[1])))

            # The reference traversal begins after the first seed, skips the
            # second seed, and allows two empty exposures. Check whether any
            # reachable prefix can satisfy member count and minimum span.
            possible_members = 2
            empty_exposures = 0
            earliest_time = min(first.time_tai_mjd, second.time_tai_mjd)
            root_viable = False
            for exp_id in exps[i + 1 :]:
                if exp_id == exp_second:
                    continue
                options = option_sets.get(exp_id, ())
                if options:
                    possible_members += 1
                else:
                    empty_exposures += 1
                latest_time = max(d.time_tai_mjd for d in by_exp[exp_id])
                if (
                    possible_members >= 4
                    and empty_exposures <= 2
                    and (latest_time - earliest_time) * 1440 >= 20
                ):
                    root_viable = True
                    break
            if not root_viable:
                root_impossible_seeds += 1
                continue
            viable_seeds += 1
            examined_seeds = viable_seeds
            if viable_seeds > max_seed_pairs:
                raise capacity("root_viable_seeds")

            def visit(
                k: int,
                missing: int,
                *,
                first=first,
                second=second,
                origin_ra=origin_ra,
                origin_dec=origin_dec,
                seed_xy=seed_xy,
                velocity=velocity,
                dt_min=dt_min,
                selected=selected,
                option_sets=option_sets,
            ) -> None:
                nonlocal active
                active += 1
                if active > max_hypotheses:
                    raise capacity("active_hypotheses")
                if monotonic() - start_clock > deadline_seconds:
                    raise capacity("deadline")
                if len(selected) >= 4:
                    try:
                        fit = fit_tracklet(selected)
                    except ValueError:
                        fit = None
                    if fit is not None:
                        members = sorted(
                            selected,
                            key=lambda item: (item.time_tai_mjd, item.detection_id),
                        )
                        span_min = (members[-1].time_tai_mjd - members[0].time_tai_mjd) * 1440
                        covs = [np.asarray(m.covariance_arcsec2) for m in members]
                        residuals = np.asarray(fit.residuals_arcsec)
                        mahal = [
                            float(r @ np.linalg.solve(c, r))
                            for r, c in zip(residuals, covs, strict=True)
                        ]
                        endpoint_sigma = np.sqrt(np.linalg.eigvalsh(covs[0] + covs[-1]).max())
                        endpoint_xy = tangent_xy(
                            np.array([members[0].ra_deg, members[-1].ra_deg]),
                            np.array([members[0].dec_deg, members[-1].dec_deg]),
                            origin_ra,
                            origin_dec,
                        )
                        displacement = float(np.linalg.norm(endpoint_xy[1] - endpoint_xy[0]))
                        accepted = (
                            20 <= span_min <= 120
                            and fit.dof > 0
                            and fit.reduced_chi2 <= max_chi2_reduced
                            and max(mahal) <= 3.5**2
                            and max(np.linalg.norm(residuals, axis=1)) <= 1.5
                            and min_speed <= fit.speed_arcsec_min <= max_speed
                            and displacement > max(3.0, 5 * endpoint_sigma)
                            and fit.speed_snr >= 5.0
                        )
                        if accepted:
                            fits[fit.member_ids] = fit
                            if len(fits) > max_final_hypotheses:
                                raise capacity("final_hypotheses")
                if k >= len(exps):
                    return
                # Upper bounds are deliberately optimistic. Check each reachable
                # prefix because an acceptable partial fit can precede later misses.
                selected_exp_ids = {d.exposure_id for d in selected}
                prefix_options = 0
                prefix_empty = 0
                viable_prefix = False
                earliest = min(d.time_tai_mjd for d in selected)
                for future_exp in exps[k:]:
                    if future_exp not in selected_exp_ids:
                        options = option_sets.get(future_exp, ())
                        if options:
                            prefix_options += 1
                        else:
                            prefix_empty += 1
                    if len(selected) + prefix_options >= 4 and prefix_empty <= 2 - missing:
                        latest_times = [
                            float(np.mean([d.time_tai_mjd for d in by_exp[e]]))
                            for e in exps[k:]
                            if e not in selected_exp_ids and option_sets.get(e)
                        ]
                        if latest_times and (max(latest_times) - earliest) * 1440 >= 20:
                            viable_prefix = True
                            break
                if not viable_prefix:
                    return
                exp_id = exps[k]
                if exp_id in {d.exposure_id for d in selected}:
                    visit(k + 1, missing)
                    return
                options = option_sets.get(exp_id, ())
                for _, _, candidate in options:
                    selected.append(candidate)
                    visit(k + 1, missing)
                    selected.pop()
                if missing < 2:
                    visit(k + 1, missing + 1)

            visit(i + 1, misses)

    ordered = sorted(
        fits.values(), key=lambda f: (-len(f.member_ids), f.reduced_chi2, f.member_ids)
    )
    sets = [set(f.member_ids) for f in ordered]
    maximal = []
    discarded = []
    for i, fit in enumerate(ordered):
        supersets = [j for j, other in enumerate(sets) if sets[i] < other]
        if supersets:
            discarded.append(
                {
                    "member_ids": fit.member_ids,
                    "reason": "passing_strict_superset",
                    "superset_member_ids": ordered[supersets[0]].member_ids,
                }
            )
        else:
            maximal.append(fit)
    conflict_edges = [
        (i, j)
        for i, j in combinations(range(len(maximal)), 2)
        if set(maximal[i].member_ids) & set(maximal[j].member_ids)
    ]
    graph: dict[int, set[int]] = {}
    for i, j in conflict_edges:
        graph.setdefault(i, set()).add(j)
        graph.setdefault(j, set()).add(i)
    output = list(maximal)
    seen: set[int] = set()
    group_id = 0
    for node in sorted(graph):
        if node in seen:
            continue
        component = {node}
        stack = [node]
        while stack:
            current = stack.pop()
            for neighbor in graph[current] - component:
                component.add(neighbor)
                stack.append(neighbor)
        seen.update(component)
        conflict_name = f"conflict-{group_id:04d}"
        group_id += 1
        for index in component:
            output[index] = replace(
                output[index],
                flags=(*output[index].flags, "ambiguous_association"),
                conflict_group=conflict_name,
            )
    output = [
        replace(item, rank=index + 1)
        for index, item in enumerate(
            sorted(output, key=lambda f: (-len(f.member_ids), f.reduced_chi2, f.member_ids))
        )
    ]
    return LinkResult(
        tuple(output),
        tuple(discarded),
        len(duplicate_flags),
        examined_seeds,
        active,
        len(fits),
        group_id,
        raw_candidate_pairs,
        exact_admissible_seeds,
        root_impossible_seeds,
        viable_seeds,
        monotonic() - start_clock,
        rss_high_water_bytes(),
    )


def bounded_link_result(detections: list[Detection], **kwargs) -> LinkResult:
    """Run the bounded linker and retain counters/timing/RSS on capacity errors."""
    from threading import Event, Thread

    started = monotonic()
    stop_sampling = Event()
    peak_rss = 0

    def sample_rss() -> None:
        nonlocal peak_rss
        status = Path("/proc/self/status")
        while not stop_sampling.wait(0.01):
            try:
                for line in status.read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        peak_rss = max(peak_rss, int(line.split()[1]) * 1024)
                        break
            except (OSError, ValueError, IndexError):
                break

    sampler = Thread(target=sample_rss, name="link-rss-sampler", daemon=True)
    sampler.start()
    try:
        result = _bounded_link_result_impl(detections, **kwargs)
        stop_sampling.set()
        sampler.join(timeout=1)
        return replace(
            result,
            linker_elapsed_seconds=monotonic() - started,
            peak_rss_bytes=peak_rss or result.peak_rss_bytes,
        )
    except CapacityError as error:
        stop_sampling.set()
        sampler.join(timeout=1)
        diagnostics = getattr(error, "diagnostics", {})
        diagnostics.update(
            linker_elapsed_seconds=monotonic() - started,
            peak_rss_bytes=peak_rss or diagnostics.get("peak_rss_bytes"),
        )
        error.diagnostics = diagnostics
        raise
    finally:
        stop_sampling.set()


def bounded_link(detections: list[Detection], **kwargs) -> list[Tracklet]:
    """Compatibility helper returning all passing alternatives with conflicts flagged."""
    return list(bounded_link_result(detections, **kwargs).tracklets)
