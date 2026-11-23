#!/usr/bin/env python3
"""Experiment 3b: Phase-03 All-8-Window Ablation (Frozen Baseline vs R4 allow OBJ_MERGED + R1/R3
vs clean=False + R4 + R1/R3 vs Leave-One-Out Median Difference Imaging + clean=False).

Directly tests whether fixing OBJ_MERGED (SEP flag 1), clean=True, and image differencing
recovers Phase-03's missed bright-clean asteroids (22106 V=15.9, 33744 V=18.45, 215255 V=17.91, 131381)
while eliminating the hidden false tracklet 1e66cac59f41 in 50eb277f.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from astropy.coordinates import SkyCoord

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp3_pipeline_remedies_ablation import (
    extract_candidates_fast,
    filter_diff_dipoles,
    is_persistent_false_tracklet,
    link_with_cfg,
    make_diff_exposures,
)

from indoria.experiments.config import load_phase02_config
from indoria.experiments.workflow import _crop_set, _registration
from indoria.images.preparation import prepare_exposure
from indoria.motion.extract import extract_candidates
from indoria.motion.link import suppress_stationary

ROOT = Path("/home/aindoria/Projects/indoria-survey")
OUT_DIR = ROOT / "exploratory/independent-audit-2026-11-23"


def match_p3_tracklets(tracklets, det_lookup, truth_exps_by_id: dict[str, dict]):
    recovered = False
    unmatched = 0
    for trk in tracklets:
        n_hit = 0
        for mid in trk.member_ids:
            d = det_lookup[mid]
            mp = truth_exps_by_id.get(str(d.exposure_id))
            if mp is None:
                continue
            s = float(
                SkyCoord(d.ra_deg, d.dec_deg, unit="deg")
                .separation(SkyCoord(mp["ra_deg"], mp["dec_deg"], unit="deg"))
                .arcsec
            )
            if s <= 2.0:
                n_hit += 1
        if n_hit >= 4:
            recovered = True
        else:
            unmatched += 1
    return recovered, unmatched


def main() -> None:
    t0 = time.monotonic()
    config = load_phase02_config(ROOT / "configs/phase02/detect-link.toml", ROOT)
    p3_score = json.loads(
        (ROOT / "runs/phase03/scores/38ce2b5fa4e526eb282605ca951de82aaf8ea5d72bfc37f9ddd6dc885060d0c0.json").read_text()
    )
    rows = []
    for cs in p3_score["case_scores"]:
        cid = cs["case_id"]
        obj_num = cs["object_number"]
        strata = cs["strata"]
        tv_path = ROOT / f"data/derived/phase03-cadence-first-v1/truth-vault/{cid}-{obj_num}.json"
        tv = json.loads(tv_path.read_text())
        truth_exps = {
            str(e["exposure_id"]): e["midpoint_prediction"]
            for e in tv["exposures"]
        }
        obs_path = ROOT / f"data/derived/phase03-cadence-first-v1/blind-bundles-distinct-preparation-final/{cid}/data/derived/phase03/observation-set.json"
        obs_set = json.loads(obs_path.read_text())
        print(f"\n=== Phase 03 case={cid} obj={obj_num} strata={strata} (frozen rec={cs['recovered']}) ===", flush=True)

        prepared = [
            prepare_exposure(ROOT / ex["science"]["path"], ROOT / ex["mask"]["path"], ex["row"], exposure_id=ex["exposure_id"])
            for ex in obs_set["exposures"]
        ]
        cropped, _ = _crop_set(prepared, int(config.values["preparation"]["roi_pixels"]))

        # Baseline extraction (vectorized equivalent of exact frozen Phase 02)
        def extract_raw(scatter: float):
            return [
                extract_candidates_fast(
                    exp.image, exp.mask, exp.wcs,
                    exposure_id=exp.exposure_id, time_tai_mjd=exp.midpoint_tai_mjd,
                    seeing_fwhm_px=exp.seeing_fwhm_px, registration_scatter_arcsec=scatter,
                    exposure_seconds=exp.exposure_seconds,
                    time_source=exp.quality["source_time_keyword"],
                    config_sha256=config.normalized_sha256,
                    covariance_scale=config.values["covariance"]["global_scale"],
                    low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
                    clean=True, allow_obj_merged=False,
                )
                for exp in cropped
            ]

        dets_f = extract_raw(0.2)
        reg_sc, _ = _registration(dets_f[0], dets_f[1:], cropped[0].image.shape)
        if reg_sc > 0.2:
            dets_f = extract_raw(reg_sc)
        dets = [d for fr in dets_f for d in fr]
        det_lookup = {d.detection_id: d for d in dets}

        def rec_var(vname: str, li_list, res, t_s: float, st: str, lookup, apply_r3: bool = False):
            if res is None:
                rows.append({"case_id": cid, "object_number": obj_num, "strata": ",".join(strata), "variant": vname, "linker_input": sum(d.eligible for d in li_list), "link_s": t_s, "status": st, "recovered": False, "unmatched": 0})
            else:
                trks = tuple(t for t in res.tracklets if not is_persistent_false_tracklet(t, lookup, cropped)) if apply_r3 else res.tracklets
                rec_k, unm_k = match_p3_tracklets(trks, lookup, truth_exps)
                rows.append({"case_id": cid, "object_number": obj_num, "strata": ",".join(strata), "variant": vname, "linker_input": sum(d.eligible for d in li_list), "link_s": t_s, "status": st, "recovered": rec_k, "unmatched": unm_k})

        # V0 Baseline
        stat0, _, _ = suppress_stationary([d for d in dets if d.eligible])
        li0 = [replace(d, eligible=False) if d.detection_id in stat0 else d for d in dets]
        res0, t_v0, st0 = link_with_cfg(li0, config, deadline_seconds=45.0)
        rec_var("V0_baseline", li0, res0, t_v0, st0, det_lookup, apply_r3=False)

        # V3 R4 (allow OBJ_MERGED flag 1) + R1 all-row + R3 pixel veto
        stat1, _, _ = suppress_stationary(dets)
        dets_r4 = [
            replace(d, eligible=True, quality_reasons=())
            if (not d.eligible and d.quality_reasons == ("extraction_flags",) and d.flags == 1)
            else d
            for d in dets
        ]
        li3 = [replace(d, eligible=False) if d.detection_id in stat1 else d for d in dets_r4]
        res3, t_v3, st3 = link_with_cfg(li3, config, deadline_seconds=45.0)
        rec_var("V3_R4_merged_R1_R3", li3, res3, t_v3, st3, det_lookup, apply_r3=True)

        # V4 Leave-One-Out Median Difference Imaging + dipole filter + clean=False + allow OBJ_MERGED
        diff_frames = make_diff_exposures(cropped)
        diff_dets = []
        for exp, (dimg, dbad, dwcs, rimg) in zip(cropped, diff_frames, strict=True):
            found = extract_candidates_fast(
                dimg, dbad, dwcs,
                exposure_id=exp.exposure_id, time_tai_mjd=exp.midpoint_tai_mjd,
                seeing_fwhm_px=exp.seeing_fwhm_px, registration_scatter_arcsec=max(0.2, reg_sc),
                exposure_seconds=exp.exposure_seconds,
                time_source=exp.quality["source_time_keyword"],
                config_sha256=config.normalized_sha256,
                covariance_scale=config.values["covariance"]["global_scale"],
                low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
                clean=False, allow_obj_merged=True,
            )
            diff_dets.extend(filter_diff_dipoles(found, dimg, rimg))
        diff_lookup = {d.detection_id: d for d in diff_dets}
        stat_d, _, _ = suppress_stationary(diff_dets)
        li_d = [replace(d, eligible=False) if d.detection_id in stat_d else d for d in diff_dets]
        res_d, t_vd, std = link_with_cfg(li_d, config, deadline_seconds=45.0)
        rec_var("V4_DIFF_cleanFalse", li_d, res_d, t_vd, std, diff_lookup, apply_r3=False)

        # V5 Raw clean=False + R4 + R1 + R3
        cf_dets = []
        for exp in cropped:
            cf_dets.extend(
                extract_candidates_fast(
                    exp.image, exp.mask, exp.wcs,
                    exposure_id=exp.exposure_id, time_tai_mjd=exp.midpoint_tai_mjd,
                    seeing_fwhm_px=exp.seeing_fwhm_px, registration_scatter_arcsec=max(0.2, reg_sc),
                    exposure_seconds=exp.exposure_seconds,
                    time_source=exp.quality["source_time_keyword"],
                    config_sha256=config.normalized_sha256,
                    covariance_scale=config.values["covariance"]["global_scale"],
                    low_snr_inflation=config.values["covariance"]["low_snr_inflation"],
                    clean=False, allow_obj_merged=True,
                )
            )
        cf_lookup = {d.detection_id: d for d in cf_dets}
        stat_cf, _, _ = suppress_stationary(cf_dets)
        li_cf = [replace(d, eligible=False) if d.detection_id in stat_cf else d for d in cf_dets]
        res_cf, t_vcf, stcf = link_with_cfg(li_cf, config, deadline_seconds=45.0)
        rec_var("V5_RAW_cleanFalse_R4_R1_R3", li_cf, res_cf, t_vcf, stcf, cf_lookup, apply_r3=True)

        for r in rows[-4:]:
            print(f"  {r['variant']:26} li={r['linker_input']:5d} t={r['link_s']:5.2f}s st={r['status']:16} rec={str(r['recovered']):5} unm={r['unmatched']}", flush=True)

    agg = {}
    for r in rows:
        v = r["variant"]
        a = agg.setdefault(v, {"variant": v, "recovered_count": 0, "bright_clean_recovered": 0, "unmatched_total": 0, "sum_linker_input": 0, "sum_link_s": 0.0, "recovered_objs": []})
        if r["recovered"]:
            a["recovered_count"] += 1
            a["recovered_objs"].append(f"{r['object_number']}({r['case_id'][:6]})")
            if "bright_clean" in r["strata"]:
                a["bright_clean_recovered"] += 1
        a["unmatched_total"] += r["unmatched"]
        a["sum_linker_input"] += r["linker_input"]
        a["sum_link_s"] = round(a["sum_link_s"] + r["link_s"], 3)

    out = {"experiment": "exp3b_phase03_ablation", "elapsed_seconds": round(time.monotonic() - t0, 2), "aggregate": list(agg.values()), "per_case": rows}
    (OUT_DIR / "exp3b_phase03_ablation.json").write_text(json.dumps(out, indent=2))
    with (OUT_DIR / "exp3b_phase03_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\n=== EXP 3b AGGREGATE (ALL 8 PHASE-03 WINDOWS) ===")
    for a in agg.values():
        print(f"{a['variant']:26} rec={a['recovered_count']}/8 (bright_clean={a['bright_clean_recovered']}/3) unm={a['unmatched_total']} li={a['sum_linker_input']:5d} t={a['sum_link_s']:6.2f}s objs={a['recovered_objs']}")


if __name__ == "__main__":
    main()
