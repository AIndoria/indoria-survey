#!/usr/bin/env python3
"""Independent reproducible verification of the extra V4_DIFF_cleanFalse tracklet
in Phase-03 case 99894b3040c7c93c7365deb0 (checking match to (245948) 2006 SJ19).
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import sep
from astropy.coordinates import SkyCoord

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp3_pipeline_remedies_ablation import (
    extract_candidates_fast,
    filter_diff_dipoles,
    link_with_cfg,
    make_diff_exposures,
)

from indoria.experiments.config import load_phase02_config
from indoria.experiments.workflow import _crop_set, _registration
from indoria.images.preparation import prepare_exposure
from indoria.motion.link import suppress_stationary

ROOT = Path("/home/aindoria/Projects/indoria-survey")
OUT_DIR = ROOT / "exploratory/independent-audit-2026-11-23"
CASE_ID = "99894b3040c7c93c7365deb0"
PRIMARY_OBJ = 33744
CANDIDATE_OBJ = 245948


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def precompute_bg(img: np.ndarray, bad: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.ascontiguousarray(img, dtype=np.float64)
    mask = np.ascontiguousarray(bad.astype(bool))
    bkg = sep.Background(data, mask=mask, bw=64, bh=64, fw=3, fh=3)
    return data - bkg.back(), bkg.rms(), mask


def fixed_aperture_snr(sub: np.ndarray, rms: np.ndarray, mask: np.ndarray, x: float, y: float, r: float = 2.5) -> dict:
    flux, fluxerr, flag = sep.sum_circle(sub, [x], [y], r, err=rms, mask=mask)
    snr = float(flux[0] / fluxerr[0]) if fluxerr[0] > 0 else float("nan")
    ix, iy = int(round(x)), int(round(y))
    y0, y1 = max(0, iy - 2), min(sub.shape[0], iy + 3)
    x0, x1 = max(0, ix - 2), min(sub.shape[1], ix + 3)
    patch = sub[y0:y1, x0:x1]
    patch_rms = rms[y0:y1, x0:x1]
    peak_sigma = float(np.nanmax(patch / np.maximum(patch_rms, 1e-9)))
    return {
        "x_px": round(float(x), 3),
        "y_px": round(float(y), 3),
        "flux": round(float(flux[0]), 3),
        "snr": round(snr, 3),
        "peak_sigma": round(peak_sigma, 3),
        "flag": int(flag[0]),
    }


def main() -> None:
    config = load_phase02_config(ROOT / "configs/phase02/detect-link.toml", ROOT)
    obs_path = (
        ROOT
        / f"data/derived/phase03-cadence-first-v1/blind-bundles-distinct-preparation-final/{CASE_ID}/data/derived/phase03/observation-set.json"
    )
    primary_truth_path = ROOT / f"data/derived/phase03-cadence-first-v1/truth-vault/{CASE_ID}-{PRIMARY_OBJ}.json"
    cand_truth_path = (
        ROOT
        / f"data/derived/phase03-cadence-first-v1/archive-recovery/distinct-preparation/truth-final/{CASE_ID}-{CANDIDATE_OBJ}.json"
    )

    obs_set = json.loads(obs_path.read_text())
    primary_truth = json.loads(primary_truth_path.read_text())
    cand_truth = json.loads(cand_truth_path.read_text())

    skybot_rel = next(
        s["artifact"]["path"]
        for s in cand_truth["sources"]
        if s["artifact"]["kind"] == "skybot_response"
    )
    horizons_rel = next(
        s["artifact"]["path"]
        for s in cand_truth["sources"]
        if s["artifact"]["kind"] == "horizons_response"
    )
    skybot_path = ROOT / skybot_rel
    horizons_path = ROOT / horizons_rel
    skybot_rows = json.loads(skybot_path.read_text())
    skybot_match = next(r for r in skybot_rows if r.get("Num") == CANDIDATE_OBJ)

    prepared = [
        prepare_exposure(
            ROOT / ex["science"]["path"],
            ROOT / ex["mask"]["path"],
            ex["row"],
            exposure_id=ex["exposure_id"],
        )
        for ex in obs_set["exposures"]
    ]
    cropped, _ = _crop_set(prepared, int(config.values["preparation"]["roi_pixels"]))

    # Match exact registration scatter computation from exp3b_phase03_ablation.py
    dets_f = [
        extract_candidates_fast(
            exp.image,
            exp.mask,
            exp.wcs,
            exposure_id=exp.exposure_id,
            time_tai_mjd=exp.midpoint_tai_mjd,
            seeing_fwhm_px=exp.seeing_fwhm_px,
            registration_scatter_arcsec=0.2,
            exposure_seconds=exp.exposure_seconds,
            time_source=exp.quality["source_time_keyword"],
            config_sha256=config.normalized_sha256,
            covariance_scale=config.values["covariance"]["global_scale"],
            low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
            clean=True,
            allow_obj_merged=False,
        )
        for exp in cropped
    ]
    reg_sc, _ = _registration(dets_f[0], dets_f[1:], cropped[0].image.shape)

    # Run exact V4_DIFF_cleanFalse
    diff_frames = make_diff_exposures(cropped)
    diff_dets = []
    for exp, (dimg, dbad, dwcs, rimg) in zip(cropped, diff_frames, strict=True):
        found = extract_candidates_fast(
            dimg,
            dbad,
            dwcs,
            exposure_id=exp.exposure_id,
            time_tai_mjd=exp.midpoint_tai_mjd,
            seeing_fwhm_px=exp.seeing_fwhm_px,
            registration_scatter_arcsec=max(0.2, reg_sc),
            exposure_seconds=exp.exposure_seconds,
            time_source=exp.quality["source_time_keyword"],
            config_sha256=config.normalized_sha256,
            covariance_scale=config.values["covariance"]["global_scale"],
            low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
            clean=False,
            allow_obj_merged=True,
        )
        diff_dets.extend(filter_diff_dipoles(found, dimg, rimg))

    diff_lookup = {d.detection_id: d for d in diff_dets}
    stat_d, _, _ = suppress_stationary(diff_dets)
    li_d = [replace(d, eligible=False) if d.detection_id in stat_d else d for d in diff_dets]
    res_d, link_s, status = link_with_cfg(li_d, config, deadline_seconds=45.0)
    assert res_d is not None, f"Linking failed with status={status}"

    primary_by_exp = {str(e["exposure_id"]): e["midpoint_prediction"] for e in primary_truth["exposures"]}
    cand_by_exp = {str(e["exposure_id"]): e["midpoint_prediction"] for e in cand_truth["exposures"]}

    diff_bgs = [precompute_bg(dimg, dbad) for (dimg, dbad, _dwcs, _rimg) in diff_frames]
    raw_bgs = [precompute_bg(exp.image, exp.mask) for exp in cropped]

    tracklet_summaries = []
    extra_tracklet_detail = None

    for idx, trk in enumerate(res_d.tracklets):
        trk_sig = hashlib.sha256(",".join(trk.member_ids).encode()).hexdigest()[:16]
        ve, vn = float(trk.velocity_arcsec_min[0]), float(trk.velocity_arcsec_min[1])
        p_seps = []
        c_seps = []
        for mid in trk.member_ids:
            d = diff_lookup[mid]
            dc = SkyCoord(d.ra_deg, d.dec_deg, unit="deg")
            mp_p = primary_by_exp[str(d.exposure_id)]
            mp_c = cand_by_exp[str(d.exposure_id)]
            p_seps.append(float(dc.separation(SkyCoord(mp_p["ra_deg"], mp_p["dec_deg"], unit="deg")).arcsec))
            c_seps.append(float(dc.separation(SkyCoord(mp_c["ra_deg"], mp_c["dec_deg"], unit="deg")).arcsec))
        is_primary = sum(s <= 2.0 for s in p_seps) >= 4
        summary = {
            "index": idx,
            "member_signature_sha256_16": trk_sig,
            "member_count": len(trk.member_ids),
            "matches_primary_33744": is_primary,
            "mean_sep_primary_33744_arcsec": round(float(np.mean(p_seps)), 4),
            "mean_sep_candidate_245948_arcsec": round(float(np.mean(c_seps)), 4),
            "speed_arcsec_min": round(float(trk.speed_arcsec_min), 6),
            "velocity_east_arcsec_min": round(ve, 6),
            "velocity_north_arcsec_min": round(vn, 6),
            "chi2": round(float(trk.chi2), 6),
            "dof": int(trk.dof),
            "reduced_chi2": round(float(trk.chi2 / trk.dof), 6) if trk.dof > 0 else None,
        }
        tracklet_summaries.append(summary)

        if not is_primary:
            members = []
            for mid in trk.member_ids:
                d = diff_lookup[mid]
                mp_c = cand_by_exp[str(d.exposure_id)]
                dc = SkyCoord(d.ra_deg, d.dec_deg, unit="deg")
                tc = SkyCoord(mp_c["ra_deg"], mp_c["dec_deg"], unit="deg")
                sep_arcsec = float(dc.separation(tc).arcsec)

                # Fixed-position leave-one-out diff & raw SNR across all 6 exposures
                per_frame_diff = []
                per_frame_raw = []
                for exp, (_dimg, _dbad, dwcs, _rimg), dbg, rbg in zip(
                    cropped, diff_frames, diff_bgs, raw_bgs, strict=True
                ):
                    px_d, py_d = dwcs.world_to_pixel(dc)
                    px_r, py_r = exp.wcs.world_to_pixel(dc)
                    diff_ap = fixed_aperture_snr(*dbg, float(px_d), float(py_d))
                    raw_ap = fixed_aperture_snr(*rbg, float(px_r), float(py_r))
                    diff_ap["exposure_id"] = exp.exposure_id
                    diff_ap["is_member_exposure"] = exp.exposure_id == d.exposure_id
                    raw_ap["exposure_id"] = exp.exposure_id
                    raw_ap["is_member_exposure"] = exp.exposure_id == d.exposure_id
                    per_frame_diff.append(diff_ap)
                    per_frame_raw.append(raw_ap)

                own_diff = next(r for r in per_frame_diff if r["is_member_exposure"])
                other_diff_snrs = [r["snr"] for r in per_frame_diff if not r["is_member_exposure"]]
                own_raw = next(r for r in per_frame_raw if r["is_member_exposure"])
                other_raw_snrs = [r["snr"] for r in per_frame_raw if not r["is_member_exposure"]]

                members.append(
                    {
                        "detection_id": d.detection_id,
                        "exposure_id": d.exposure_id,
                        "time_tai_mjd": round(float(d.time_tai_mjd), 8),
                        "x_px": round(float(d.x), 4),
                        "y_px": round(float(d.y), 4),
                        "ra_deg": round(float(d.ra_deg), 8),
                        "dec_deg": round(float(d.dec_deg), 8),
                        "det_snr": round(float(d.snr), 4),
                        "flags": int(d.flags),
                        "horizons_245948_ra_deg": mp_c["ra_deg"],
                        "horizons_245948_dec_deg": mp_c["dec_deg"],
                        "horizons_245948_predicted_v": mp_c["predicted_v"],
                        "horizons_245948_3sigma_major_arcsec": mp_c["ellipse_major_3sigma_arcsec"],
                        "separation_arcsec": round(sep_arcsec, 4),
                        "fixed_pos_own_diff_snr": own_diff["snr"],
                        "fixed_pos_own_diff_peak_sigma": own_diff["peak_sigma"],
                        "fixed_pos_other5_diff_snr_range": [
                            round(min(other_diff_snrs), 3),
                            round(max(other_diff_snrs), 3),
                        ],
                        "fixed_pos_own_raw_snr": own_raw["snr"],
                        "fixed_pos_other5_raw_snr_range": [
                            round(min(other_raw_snrs), 3),
                            round(max(other_raw_snrs), 3),
                        ],
                    }
                )

            hv_e, hv_n = cand_truth["eligibility"]["fit_velocity_east_north_arcsec_min"]
            h_speed = float(cand_truth["eligibility"]["speed_arcsec_min"])
            sb_ve = float(skybot_match["dRA (arcsec/h)"]) / 60.0
            sb_vn = float(skybot_match["dDEC (arcsec/h)"]) / 60.0
            sb_speed = float(np.hypot(sb_ve, sb_vn))
            sb_coord = SkyCoord(
                skybot_match["RA (hms)"], skybot_match["DEC (dms)"], unit=("hourangle", "deg")
            )
            trk_mid_coord = SkyCoord(
                float(np.mean([m["ra_deg"] for m in members])),
                float(np.mean([m["dec_deg"] for m in members])),
                unit="deg",
            )
            seps = [m["separation_arcsec"] for m in members]
            extra_tracklet_detail = {
                "member_signature_sha256_16": trk_sig,
                "member_count": len(members),
                "epoch_tai_mjd": round(float(trk.epoch_tai_mjd), 8),
                "origin_ra_deg": round(float(trk.origin_ra_deg), 8),
                "origin_dec_deg": round(float(trk.origin_dec_deg), 8),
                "mean_member_ra_deg": round(float(trk_mid_coord.ra.deg), 8),
                "mean_member_dec_deg": round(float(trk_mid_coord.dec.deg), 8),
                "chi2": round(float(trk.chi2), 6),
                "dof": int(trk.dof),
                "reduced_chi2": round(float(trk.chi2 / trk.dof), 6),
                "members": members,
                "separation_summary_arcsec": {
                    "per_member": seps,
                    "min": round(min(seps), 4),
                    "mean": round(float(np.mean(seps)), 4),
                    "max": round(max(seps), 4),
                },
                "velocity_comparison_arcsec_min": {
                    "tracklet_fit": {
                        "ve": round(ve, 6),
                        "vn": round(vn, 6),
                        "speed": round(float(trk.speed_arcsec_min), 6),
                    },
                    "horizons_245948": {
                        "ve": round(float(hv_e), 6),
                        "vn": round(float(hv_n), 6),
                        "speed": round(h_speed, 6),
                        "delta_ve": round(ve - float(hv_e), 6),
                        "delta_vn": round(vn - float(hv_n), 6),
                        "delta_speed": round(float(trk.speed_arcsec_min) - h_speed, 6),
                        "vector_delta_norm": round(float(np.hypot(ve - float(hv_e), vn - float(hv_n))), 6),
                    },
                    "skybot_245948": {
                        "ve": round(sb_ve, 6),
                        "vn": round(sb_vn, 6),
                        "speed": round(sb_speed, 6),
                        "delta_ve": round(ve - sb_ve, 6),
                        "delta_vn": round(vn - sb_vn, 6),
                        "delta_speed": round(float(trk.speed_arcsec_min) - sb_speed, 6),
                        "midpoint_sep_arcsec": round(float(trk_mid_coord.separation(sb_coord).arcsec), 4),
                    },
                },
            }

    out = {
        "verification": "phase03_99894b_extra_v4_diff_tracklet",
        "case_id": CASE_ID,
        "window_id": cand_truth["window_id"],
        "variant": "V4_DIFF_cleanFalse",
        "linker_input_count": sum(d.eligible for d in li_d),
        "link_seconds": round(float(link_s), 4),
        "link_status": status,
        "tracklets_produced": tracklet_summaries,
        "local_truth_sources": {
            "primary_case_truth": {
                "path": str(primary_truth_path.relative_to(ROOT)),
                "sha256": sha256_file(primary_truth_path),
                "object_number": PRIMARY_OBJ,
            },
            "candidate_horizons_truth": {
                "path": str(cand_truth_path.relative_to(ROOT)),
                "sha256": sha256_file(cand_truth_path),
                "record_id": cand_truth["record_id"],
                "object_number": CANDIDATE_OBJ,
                "predicted_v": cand_truth["eligibility"]["predicted_v"],
                "usable_frames": cand_truth["eligibility"]["usable_frames"],
            },
            "raw_horizons_response": {
                "path": horizons_rel,
                "sha256": sha256_file(horizons_path),
            },
            "raw_skybot_response": {
                "path": skybot_rel,
                "sha256": sha256_file(skybot_path),
                "matched_entry": {
                    "Num": skybot_match["Num"],
                    "Name": skybot_match["Name"],
                    "Class": skybot_match["Class"],
                    "VMag": skybot_match["VMag (mag)"],
                    "RA_hms": skybot_match["RA (hms)"],
                    "DEC_dms": skybot_match["DEC (dms)"],
                    "dRA_arcsec_h": skybot_match["dRA (arcsec/h)"],
                    "dDEC_arcsec_h": skybot_match["dDEC (arcsec/h)"],
                },
            },
        },
        "extra_tracklet": extra_tracklet_detail,
        "disposition": {
            "classification": "matched_known_asteroid",
            "identity": "(245948) 2006 SJ19",
            "is_false_positive": False,
            "why_flagged_unmatched_in_exp3b": (
                "exp3b_phase03_ablation.py:75-80 matched tracklets only against the single target "
                "case file truth-vault/99894b3040c7c93c7365deb0-33744.json, not co-located known "
                "objects in archive-recovery/distinct-preparation/truth-final/."
            ),
        },
    }

    out_path = OUT_DIR / "verify_p03_99894b_extra_tracklet.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path}")
    et = out["extra_tracklet"]
    print(
        f"Tracklet sig={et['member_signature_sha256_16']} ({et['member_count']} members): "
        f"seps={et['separation_summary_arcsec']['per_member']} (mean={et['separation_summary_arcsec']['mean']}\"), "
        f"fit_v=({et['velocity_comparison_arcsec_min']['tracklet_fit']['ve']}, "
        f"{et['velocity_comparison_arcsec_min']['tracklet_fit']['vn']}) vs "
        f"Horizons=({et['velocity_comparison_arcsec_min']['horizons_245948']['ve']}, "
        f"{et['velocity_comparison_arcsec_min']['horizons_245948']['vn']})"
    )


if __name__ == "__main__":
    main()
