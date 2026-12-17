"""Independent Red-Team Iso-Accuracy Parallel Raw-Data Forensic Auditor (Audit #17)
for `real-shift-heat-inversion`.

HARD RULE: Read-only on all existing files in /working_dir/c_5bdd29b886e937de/.
Writes ONLY to:
  - /working_dir/c_5bdd29b886e937de/v7_iso_parallel_rawdata_audit.py
  - /working_dir/c_5bdd29b886e937de/v7_iso_parallel_rawdata_results.json

Mandatory Forensic Checks:
  1. Bottom-Up Raw-Array Recomputation (Zero Trust in Summary Blocks) for Audits #14, #15, #16.
  2. Strict Iso-Accuracy & Iso-Certificate Fairness Audit across all methods & cells,
     plus cross-audit deterministic consistency (#14, #15, #16, and earlier parallel JSONs).
  3. Repeat-Level Stability, Outlier (max/min > 1.25), Paired eff_cores Asymmetry,
     and Audit #16 CPU-only vs Wall-only vs Dual Wall+CPU Scorecard Sensitivity.
  4. Targeted Live Spot-Check (<= 60s) calibrating fix_iso_cert a-posteriori cert_rel
     strictly within [0.99, 1.01] x cert_rel_vp on U1/U3 cells where cert_fix/vp < 0.95,
     plus live P1 vs P2_warm bit-consistency verification.
"""

import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import math
import multiprocessing as mp
import resource
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

BASE_DIR = Path("/working_dir/c_5bdd29b886e937de")
sys.path.insert(0, str(BASE_DIR))

from v7_iter4_bench import (
    design_fixed_minimax,
    design_matched_vp_from_fixed,
    exact_quadform_reference,
)
from v7_cross_op_iso_e2e_audit import (
    ILU_DROP_TOL,
    ILU_FILL_FACTOR,
    blind_alt_buckets,
    build_op,
    make_probes,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

TOL_NUM = 1e-6


def _iqr(arr):
    a = np.asarray(arr, dtype=float)
    return float(np.percentile(a, 75) - np.percentile(a, 25))


def _check_close(mismatches, loc, key, recomp, rep):
    if rep is None or not isinstance(rep, (int, float)) or not math.isfinite(rep):
        mismatches.append(dict(loc=loc, key=key, recomputed=recomp, reported=rep, diff="non-finite/missing"))
        return
    diff = abs(float(recomp) - float(rep))
    if diff > TOL_NUM:
        mismatches.append(dict(loc=loc, key=key, recomputed=float(recomp), reported=float(rep), diff=float(diff)))


def _verdict_dual(wsp, csp, iso_ok, nc_ok):
    if not nc_ok:
        return "INVALID_NC"
    if not iso_ok:
        return "INVALID_ISO"
    if wsp > 1.05 and csp > 1.05:
        return "WIN"
    if wsp < 0.95 or csp < 0.95:
        return "LOSS"
    return "TIE"


def _verdict_single(sp_val, iso_ok, nc_ok):
    if not nc_ok:
        return "INVALID_NC"
    if not iso_ok:
        return "INVALID_ISO"
    if sp_val > 1.05:
        return "WIN"
    if sp_val < 0.95:
        return "LOSS"
    return "TIE"


# ===========================================================================
# CHECK 1: BOTTOM-UP RAW-ARRAY RECOMPUTATION
# ===========================================================================

def recompute_audit14(d14):
    mismatches = []
    missing_fields = []
    non_finite_count = 0
    checks_performed = 0

    tallies = {
        c: {
            "overall": {k: 0 for k in ("WIN", "LOSS", "TIE", "INVALID_ISO", "INVALID_NC")},
            "by_K": {K: {k: 0 for k in ("WIN", "LOSS", "TIE", "INVALID_ISO", "INVALID_NC")} for K in ("1", "8", "32")},
            "by_vtype": {vt: {k: 0 for k in ("WIN", "LOSS", "TIE", "INVALID_ISO", "INVALID_NC")} for vt in ("lowfreq", "white_noise")},
        }
        for c in ("fix_iso_cert", "wt", "si")
    }
    total_nc = 0
    total_iso_viol = 0
    min_cert = 1.0

    for ck, cell in d14["cells"].items():
        op, tier, vt = ck.split("|")
        for K_str in ("1", "8", "32"):
            blk = cell["P2"][K_str]
            for m in ("vp", "fix_iso_cert", "wt", "si"):
                rec = blk[m]
                for req in ("all_ms", "all_cpu_ms", "median_ms", "iqr_ms", "mean_ms",
                            "cpu_median_ms", "cpu_iqr_ms", "eff_cores", "rel_mean", "nc"):
                    if req not in rec:
                        missing_fields.append(f"A14:{ck}|K={K_str}|{m}:{req}")
                am = np.asarray(rec["all_ms"], dtype=float)
                ac = np.asarray(rec["all_cpu_ms"], dtype=float)
                if np.any(~np.isfinite(am)) or np.any(~np.isfinite(ac)):
                    non_finite_count += 1
                if not math.isfinite(rec["rel_mean"]):
                    non_finite_count += 1
                total_nc += int(rec["nc"])
                if "cert_ok_rate" in rec:
                    min_cert = min(min_cert, float(rec["cert_ok_rate"]))

                loc = f"A14:{ck}|K={K_str}|{m}"
                med_m = float(np.median(am))
                iqr_m = _iqr(am)
                mean_m = float(np.mean(am))
                med_c = float(np.median(ac))
                iqr_c = _iqr(ac)
                ec = med_c / med_m
                for k, v in (
                    ("median_ms", med_m), ("iqr_ms", iqr_m), ("mean_ms", mean_m),
                    ("cpu_median_ms", med_c), ("cpu_iqr_ms", iqr_c), ("eff_cores", ec),
                ):
                    checks_performed += 1
                    _check_close(mismatches, loc, k, v, rec.get(k))

            vp = blk["vp"]
            for c in ("fix_iso_cert", "wt", "si"):
                comp = blk[c]
                iso_ok = True if c == "fix_iso_cert" else (comp["rel_mean"] <= vp["rel_mean"] * (1.0 + 1e-12))
                if not iso_ok:
                    total_iso_viol += 1
                nc_ok = (vp["nc"] == 0 and comp["nc"] == 0)
                wsp = float(np.median(np.asarray(comp["all_ms"], float) / np.asarray(vp["all_ms"], float)))
                csp = float(np.median(np.asarray(comp["all_cpu_ms"], float) / np.asarray(vp["all_cpu_ms"], float)))
                v = _verdict_dual(wsp, csp, iso_ok, nc_ok)
                tallies[c]["overall"][v] += 1
                tallies[c]["by_K"][K_str][v] += 1
                tallies[c]["by_vtype"][vt][v] += 1

    tally_discrepancies = []
    if tallies != d14["scorecard"]["tallies"]:
        tally_discrepancies.append("scorecard.tallies mismatch")
    if total_nc != d14["scorecard"]["total_nc_across_all_methods_and_cells"]:
        tally_discrepancies.append(f"total_nc: {total_nc} vs {d14['scorecard']['total_nc_across_all_methods_and_cells']}")
    if total_iso_viol != d14["scorecard"]["total_strict_iso_violations"]:
        tally_discrepancies.append(f"total_strict_iso_violations: {total_iso_viol} vs {d14['scorecard']['total_strict_iso_violations']}")
    if abs(min_cert - d14["scorecard"]["min_cert_ok_rate"]) > TOL_NUM:
        tally_discrepancies.append(f"min_cert_ok_rate: {min_cert} vs {d14['scorecard']['min_cert_ok_rate']}")

    return dict(
        audit="Audit #14 (v7_cross_op_iso_e2e_results.json)",
        n_cells=30,
        checks_performed=checks_performed,
        numeric_mismatches_count=len(mismatches),
        numeric_mismatches_sample=mismatches[:10],
        missing_fields_count=len(missing_fields),
        non_finite_count=non_finite_count,
        tally_discrepancies_count=len(tally_discrepancies),
        tally_discrepancies=tally_discrepancies,
        recomputed_total_nc=total_nc,
        recomputed_total_iso_violations=total_iso_viol,
        recomputed_min_cert_ok_rate=min_cert,
    )


def _check_ratio_block(mismatches, loc, arr_num, arr_den, rep_d):
    checks = 0
    a_n = np.asarray(arr_num, dtype=float)
    a_d = np.asarray(arr_den, dtype=float)
    r = a_n / a_d
    vals = {
        "ratio_of_medians": float(np.median(a_n) / np.median(a_d)),
        "paired_median": float(np.median(r)),
        "paired_iqr": _iqr(r),
        "paired_min": float(np.min(r)),
        "paired_max": float(np.max(r)),
    }
    for k, v in vals.items():
        checks += 1
        _check_close(mismatches, loc, k, v, rep_d.get(k))
    return checks, vals["paired_median"]


def recompute_audit15(d15):
    mismatches = []
    missing_fields = []
    non_finite_count = 0
    checks_performed = 0
    tally_discrepancies = []

    tallies = {
        c: {em: {k: 0 for k in ("WIN", "LOSS", "TIE", "INVALID_ISO", "INVALID_NC")} for em in ("P1", "P2_warm", "P2_cold")}
        for c in ("fix_iso_cert", "wt", "si")
    }
    flips_w = {c: [] for c in ("fix_iso_cert", "wt", "si")}
    flips_c = {c: [] for c in ("fix_iso_cert", "wt", "si")}
    total_nc = 0
    total_iso_viol = 0
    min_cert = 1.0

    # Collect scaling summary arrays
    sc_vals = {m: {"S2_warm": [], "S2_cold": [], "eff_cores_P2w": [], "imb_P2w": [], "cold_minus_warm_ms": []}
               for m in ("vp", "fix_iso_cert", "wt", "si")}
    si_kge2 = {"S2_warm": [], "S2_cold": [], "eff_cores_P2w": [], "imb_P2w": []}

    for ck, case in d15["cases"].items():
        K = case["K"]
        for m in ("vp", "fix_iso_cert", "wt", "si"):
            me = case["methods"][m]
            total_nc += int(me["nc"])
            if "cert_ok_rate" in me:
                min_cert = min(min_cert, float(me["cert_ok_rate"]))
            if not math.isfinite(me["rel_mean"]):
                non_finite_count += 1

            for em in ("P1", "P2_warm", "P2_cold"):
                rec = me[em]
                aw = np.asarray(rec["all_wall_ms"], dtype=float)
                ac = np.asarray(rec["all_cpu_ms"], dtype=float)
                ww = np.asarray(rec["all_worker_walls"], dtype=float)
                if np.any(~np.isfinite(aw)) or np.any(~np.isfinite(ac)) or np.any(~np.isfinite(ww)):
                    non_finite_count += 1

                loc = f"A15:{ck}|{m}|{em}"
                med_w = float(np.median(aw))
                iqr_w = _iqr(aw)
                mean_w = float(np.mean(aw))
                med_c = float(np.median(ac))
                iqr_c = _iqr(ac)
                ec = med_c / med_w
                w_meds = [float(np.median(ww[:, j])) for j in range(ww.shape[1])]
                w_max_med = float(np.median(np.max(ww, axis=1)))
                imb_med = float(np.median(np.max(ww, axis=1) / np.mean(ww, axis=1)))
                ovh_med = float(np.median(aw - np.max(ww, axis=1)))

                for k, v in (
                    ("median_ms", med_w), ("iqr_ms", iqr_w), ("mean_ms", mean_w),
                    ("cpu_median_ms", med_c), ("cpu_iqr_ms", iqr_c), ("eff_cores", ec),
                    ("worker_max_median_ms", w_max_med), ("load_imbalance_median", imb_med),
                    ("pool_overhead_median_ms", ovh_med),
                ):
                    checks_performed += 1
                    _check_close(mismatches, loc, k, v, rec.get(k))
                for j, wm in enumerate(w_meds):
                    checks_performed += 1
                    _check_close(mismatches, loc, f"worker_median_ms[{j}]", wm, rec["worker_median_ms"][j])

            # Scaling block
            sc = me["scaling"]
            aw_p1 = np.asarray(me["P1"]["all_wall_ms"], float)
            aw_p2w = np.asarray(me["P2_warm"]["all_wall_ms"], float)
            aw_p2c = np.asarray(me["P2_cold"]["all_wall_ms"], float)
            c1, s2w_pm = _check_ratio_block(mismatches, f"A15:{ck}|{m}|scaling.S2_warm", aw_p1, aw_p2w, sc["S2_warm"])
            c2, s2c_pm = _check_ratio_block(mismatches, f"A15:{ck}|{m}|scaling.S2_cold", aw_p1, aw_p2c, sc["S2_cold"])
            checks_performed += c1 + c2 + 3
            _check_close(mismatches, f"A15:{ck}|{m}|scaling", "eta2_warm_median", s2w_pm / 2.0, sc["eta2_warm_median"])
            _check_close(mismatches, f"A15:{ck}|{m}|scaling", "eta2_cold_median", s2c_pm / 2.0, sc["eta2_cold_median"])
            cmw = float(np.median(aw_p2c) - np.median(aw_p2w))
            _check_close(mismatches, f"A15:{ck}|{m}|scaling", "cold_minus_warm_ms", cmw, sc["cold_minus_warm_ms"])

            ec_p2w = float(np.median(me["P2_warm"]["all_cpu_ms"])) / float(np.median(aw_p2w))
            ww_p2w = np.asarray(me["P2_warm"]["all_worker_walls"], float)
            imb_p2w = float(np.median(np.max(ww_p2w, axis=1) / np.mean(ww_p2w, axis=1)))
            sc_vals[m]["S2_warm"].append(s2w_pm)
            sc_vals[m]["S2_cold"].append(s2c_pm)
            sc_vals[m]["eff_cores_P2w"].append(ec_p2w)
            sc_vals[m]["imb_P2w"].append(imb_p2w)
            sc_vals[m]["cold_minus_warm_ms"].append(cmw)
            if m == "si" and K >= 2:
                si_kge2["S2_warm"].append(s2w_pm)
                si_kge2["S2_cold"].append(s2c_pm)
                si_kge2["eff_cores_P2w"].append(ec_p2w)
                si_kge2["imb_P2w"].append(imb_p2w)

        # Comparisons
        vp_m = case["methods"]["vp"]
        for c in ("fix_iso_cert", "wt", "si"):
            comp_m = case["methods"][c]
            cmp_rep = case["comparisons"][c]
            iso_ok = True if c == "fix_iso_cert" else (comp_m["rel_mean"] <= vp_m["rel_mean"] * (1.0 + 1e-12))
            if not iso_ok:
                total_iso_viol += 1
            if iso_ok != cmp_rep["strict_iso_ok"]:
                mismatches.append(dict(loc=f"A15:{ck}|{c}", key="strict_iso_ok", recomputed=iso_ok, reported=cmp_rep["strict_iso_ok"]))
            nc_ok = (vp_m["nc"] == 0 and comp_m["nc"] == 0)
            v_by_mode = {}
            for em in ("P1", "P2_warm", "P2_cold"):
                bm = cmp_rep["by_mode"][em]
                c1, wsp = _check_ratio_block(mismatches, f"A15:{ck}|{c}|{em}.wall", comp_m[em]["all_wall_ms"], vp_m[em]["all_wall_ms"], bm["wall_speedup_vp"])
                c2, csp = _check_ratio_block(mismatches, f"A15:{ck}|{c}|{em}.cpu", comp_m[em]["all_cpu_ms"], vp_m[em]["all_cpu_ms"], bm["cpu_speedup_vp"])
                checks_performed += c1 + c2
                vv = _verdict_dual(wsp, csp, iso_ok, nc_ok)
                v_by_mode[em] = vv
                if vv != bm["verdict_vp"]:
                    tally_discrepancies.append(f"A15:{ck}|{c}|{em} verdict: {vv} vs {bm['verdict_vp']}")
                tallies[c][em][vv] += 1
            if v_by_mode["P1"] != v_by_mode["P2_warm"]:
                flips_w[c].append(f"{ck}: {v_by_mode['P1']}->{v_by_mode['P2_warm']}")
            if v_by_mode["P1"] != v_by_mode["P2_cold"]:
                flips_c[c].append(f"{ck}: {v_by_mode['P1']}->{v_by_mode['P2_cold']}")

    # Summary checks
    if tallies != d15["summary"]["tallies"]:
        tally_discrepancies.append("summary.tallies mismatch")
    if flips_w != d15["summary"]["flips_P1_to_P2_warm"]:
        tally_discrepancies.append("summary.flips_P1_to_P2_warm mismatch")
    if flips_c != d15["summary"]["flips_P1_to_P2_cold"]:
        tally_discrepancies.append("summary.flips_P1_to_P2_cold mismatch")

    for m, d_m in sc_vals.items():
        for sk, arr in d_m.items():
            rep_s = d15["summary"]["scaling_summary"][m][sk]
            for fn_name, fn in (("median", np.median), ("min", np.min), ("max", np.max)):
                checks_performed += 1
                _check_close(mismatches, f"A15:summary.scaling_summary.{m}.{sk}", fn_name, float(fn(arr)), rep_s[fn_name])
    for sk, arr in si_kge2.items():
        rep_s = d15["summary"]["scaling_summary"]["si_K_ge_2_only"][sk]
        for fn_name, fn in (("median", np.median), ("min", np.min), ("max", np.max)):
            checks_performed += 1
            _check_close(mismatches, f"A15:summary.scaling_summary.si_K_ge_2_only.{sk}", fn_name, float(fn(arr)), rep_s[fn_name])

    return dict(
        audit="Audit #15 (v7_cross_case_real_parallel_results.json)",
        n_cases=18,
        checks_performed=checks_performed,
        numeric_mismatches_count=len(mismatches),
        numeric_mismatches_sample=mismatches[:10],
        missing_fields_count=len(missing_fields),
        non_finite_count=non_finite_count,
        tally_discrepancies_count=len(tally_discrepancies),
        tally_discrepancies=tally_discrepancies,
        recomputed_total_nc=total_nc,
        recomputed_total_iso_violations=total_iso_viol,
        recomputed_min_cert_ok_rate=min_cert,
    )


def recompute_audit16(d16):
    mismatches = []
    missing_fields = []
    non_finite_count = 0
    checks_performed = 0
    tally_discrepancies = []

    tallies = {
        tier: {
            c: {em: {k: 0 for k in ("WIN", "LOSS", "TIE", "INVALID_ISO", "INVALID_NC")} for em in ("P1", "P2_warm")}
            for c in ("fix_iso_cert", "wt", "si")
        }
        for tier in ("lo", "hi")
    }
    sc_vals = {
        tier: {m: {"S2_warm": [], "eff_cores_P2w": [], "imb_P2w": []} for m in ("vp", "fix_iso_cert", "wt", "si")}
        for tier in ("lo", "hi")
    }
    total_nc = 0
    total_iso_viol = 0
    min_cert = 1.0
    n_contended_vp = 0

    for ck, case in d16["cases"].items():
        tier = case["tier"]
        modes = case["exec_modes"]
        for m in ("vp", "fix_iso_cert", "wt", "si"):
            me = case["methods"][m]
            total_nc += int(me["nc"])
            if "cert_ok_rate" in me:
                min_cert = min(min_cert, float(me["cert_ok_rate"]))
            if not math.isfinite(me["rel_mean"]):
                non_finite_count += 1
            for em in modes:
                rec = me[em]
                aw = np.asarray(rec["all_wall_ms"], dtype=float)
                ac = np.asarray(rec["all_cpu_ms"], dtype=float)
                ww = np.asarray(rec["all_worker_walls"], dtype=float)
                if np.any(~np.isfinite(aw)) or np.any(~np.isfinite(ac)) or np.any(~np.isfinite(ww)):
                    non_finite_count += 1
                loc = f"A16:{ck}|{m}|{em}"
                med_w = float(np.median(aw))
                iqr_w = _iqr(aw)
                mean_w = float(np.mean(aw))
                med_c = float(np.median(ac))
                iqr_c = _iqr(ac)
                ec = med_c / med_w
                w_meds = [float(np.median(ww[:, j])) for j in range(ww.shape[1])]
                w_max_med = float(np.median(np.max(ww, axis=1)))
                imb_med = float(np.median(np.max(ww, axis=1) / np.mean(ww, axis=1)))
                ovh_med = float(np.median(aw - np.max(ww, axis=1)))

                for k, v in (
                    ("median_ms", med_w), ("iqr_ms", iqr_w), ("mean_ms", mean_w),
                    ("cpu_median_ms", med_c), ("cpu_iqr_ms", iqr_c), ("eff_cores", ec),
                    ("worker_max_median_ms", w_max_med), ("load_imbalance_median", imb_med),
                    ("pool_overhead_median_ms", ovh_med),
                ):
                    checks_performed += 1
                    _check_close(mismatches, loc, k, v, rec.get(k))
                for j, wm in enumerate(w_meds):
                    checks_performed += 1
                    _check_close(mismatches, loc, f"worker_median_ms[{j}]", wm, rec["worker_median_ms"][j])

            sc = me["scaling"]
            aw_p1 = np.asarray(me["P1"]["all_wall_ms"], float)
            aw_p2w = np.asarray(me["P2_warm"]["all_wall_ms"], float)
            c1, s2w_pm = _check_ratio_block(mismatches, f"A16:{ck}|{m}|scaling.S2_warm", aw_p1, aw_p2w, sc["S2_warm"])
            checks_performed += c1 + 1
            _check_close(mismatches, f"A16:{ck}|{m}|scaling", "eta2_warm_median", s2w_pm / 2.0, sc["eta2_warm_median"])

            ec_p2w = float(np.median(me["P2_warm"]["all_cpu_ms"])) / float(np.median(aw_p2w))
            if m == "vp" and ec_p2w < 1.5:
                n_contended_vp += 1
            ww_p2w = np.asarray(me["P2_warm"]["all_worker_walls"], float)
            imb_p2w = float(np.median(np.max(ww_p2w, axis=1) / np.mean(ww_p2w, axis=1)))
            sc_vals[tier][m]["S2_warm"].append(s2w_pm)
            sc_vals[tier][m]["eff_cores_P2w"].append(ec_p2w)
            sc_vals[tier][m]["imb_P2w"].append(imb_p2w)

        vp_m = case["methods"]["vp"]
        for c in ("fix_iso_cert", "wt", "si"):
            comp_m = case["methods"][c]
            cmp_rep = case["comparisons"][c]
            iso_ok = True if c == "fix_iso_cert" else (comp_m["rel_mean"] <= vp_m["rel_mean"] * (1.0 + 1e-12))
            if not iso_ok:
                total_iso_viol += 1
            if iso_ok != cmp_rep["strict_iso_ok"]:
                mismatches.append(dict(loc=f"A16:{ck}|{c}", key="strict_iso_ok", recomputed=iso_ok, reported=cmp_rep["strict_iso_ok"]))
            nc_ok = (vp_m["nc"] == 0 and comp_m["nc"] == 0)
            for em in modes:
                bm = cmp_rep["by_mode"][em]
                c1, wsp = _check_ratio_block(mismatches, f"A16:{ck}|{c}|{em}.wall", comp_m[em]["all_wall_ms"], vp_m[em]["all_wall_ms"], bm["wall_speedup_vp"])
                c2, csp = _check_ratio_block(mismatches, f"A16:{ck}|{c}|{em}.cpu", comp_m[em]["all_cpu_ms"], vp_m[em]["all_cpu_ms"], bm["cpu_speedup_vp"])
                checks_performed += c1 + c2
                vv = _verdict_dual(wsp, csp, iso_ok, nc_ok)
                if vv != bm["verdict_vp"]:
                    tally_discrepancies.append(f"A16:{ck}|{c}|{em} verdict: {vv} vs {bm['verdict_vp']}")
                if em in ("P1", "P2_warm"):
                    tallies[tier][c][em][vv] += 1

    for tier in ("lo", "hi"):
        if tallies[tier] != d16["summary"]["by_tier"][tier]["tallies"]:
            tally_discrepancies.append(f"summary.by_tier.{tier}.tallies mismatch")
        for m, d_m in sc_vals[tier].items():
            for sk, arr in d_m.items():
                rep_s = d16["summary"]["by_tier"][tier]["scaling_summary"][m][sk]
                for fn_name, fn in (("median", np.median), ("min", np.min), ("max", np.max)):
                    checks_performed += 1
                    _check_close(mismatches, f"A16:summary.{tier}.{m}.{sk}", fn_name, float(fn(arr)), rep_s[fn_name])

    if n_contended_vp != d16["summary"]["n_contended_vp_eff_cores_lt_1_5"]:
        tally_discrepancies.append(f"n_contended_vp: {n_contended_vp} vs {d16['summary']['n_contended_vp_eff_cores_lt_1_5']}")

    return dict(
        audit="Audit #16 (v7_cross_case_parallel_recheck_results.json)",
        n_cases=13,
        checks_performed=checks_performed,
        numeric_mismatches_count=len(mismatches),
        numeric_mismatches_sample=mismatches[:10],
        missing_fields_count=len(missing_fields),
        non_finite_count=non_finite_count,
        tally_discrepancies_count=len(tally_discrepancies),
        tally_discrepancies=tally_discrepancies,
        recomputed_total_nc=total_nc,
        recomputed_total_iso_violations=total_iso_viol,
        recomputed_min_cert_ok_rate=min_cert,
        recomputed_n_contended_vp=n_contended_vp,
    )


# ===========================================================================
# CHECK 2: STRICT ISO-ACCURACY & ISO-CERTIFICATE FAIRNESS + CROSS-AUDIT CONSISTENCY
# ===========================================================================

def audit_iso_fairness_and_consistency(d14, d15, d16, d_repro, d_zero, d_clean):
    records = {"audit14": [], "audit15": [], "audit16": []}
    # Index for cross-audit comparison: key = (op, tier, vtype, K) -> {audit: {m: {rel_mean, cert_rel_mean}}}
    by_cell = {}

    def _add(audit_name, key, m, rel_mean, cert_rel_mean=None):
        by_cell.setdefault(key, {}).setdefault(audit_name, {})[m] = dict(
            rel_mean=float(rel_mean),
            cert_rel_mean=None if cert_rel_mean is None else float(cert_rel_mean),
        )

    # Audit 14
    for ck, cell in d14["cells"].items():
        op, tier, vt = ck.split("|")
        for K_str in ("1", "8", "32"):
            K = int(K_str)
            blk = cell["P2"][K_str]
            vp, fx, wt, si = blk["vp"], blk["fix_iso_cert"], blk["wt"], blk["si"]
            for m_name, obj in (("vp", vp), ("fix_iso_cert", fx), ("wt", wt), ("si", si)):
                _add("audit14", (op, tier, vt, K), m_name, obj["rel_mean"], obj.get("cert_rel_mean"))
            wsp_fx = float(np.median(np.asarray(fx["all_ms"]) / np.asarray(vp["all_ms"])))
            csp_fx = float(np.median(np.asarray(fx["all_cpu_ms"]) / np.asarray(vp["all_cpu_ms"])))
            wsp_wt = float(np.median(np.asarray(wt["all_ms"]) / np.asarray(vp["all_ms"])))
            csp_wt = float(np.median(np.asarray(wt["all_cpu_ms"]) / np.asarray(vp["all_cpu_ms"])))
            wsp_si = float(np.median(np.asarray(si["all_ms"]) / np.asarray(vp["all_ms"])))
            csp_si = float(np.median(np.asarray(si["all_cpu_ms"]) / np.asarray(vp["all_cpu_ms"])))
            records["audit14"].append(dict(
                cell=f"{op}|{tier}|{vt}|K={K}", op=op, tier=tier, vtype=vt, K=K,
                rel_fix_over_vp=fx["rel_mean"] / vp["rel_mean"],
                cert_fix_over_vp=fx["cert_rel_mean"] / vp["cert_rel_mean"],
                rel_wt_over_vp=wt["rel_mean"] / vp["rel_mean"],
                rel_si_over_vp=si["rel_mean"] / vp["rel_mean"],
                fix_verdict=_verdict_dual(wsp_fx, csp_fx, True, True),
                fix_wall_sp=wsp_fx, fix_cpu_sp=csp_fx,
                wt_verdict=_verdict_dual(wsp_wt, csp_wt, wt["rel_mean"] <= vp["rel_mean"], True),
                wt_wall_sp=wsp_wt,
                si_verdict=_verdict_dual(wsp_si, csp_si, si["rel_mean"] <= vp["rel_mean"], True),
                si_wall_sp=wsp_si,
            ))

    # Audit 15
    for ck, case in d15["cases"].items():
        op, vt, K = case["op_name"], case["vtype"], int(case["K"])
        tier = "lo"
        m = case["methods"]
        vp, fx, wt, si = m["vp"], m["fix_iso_cert"], m["wt"], m["si"]
        for m_name, obj in (("vp", vp), ("fix_iso_cert", fx), ("wt", wt), ("si", si)):
            _add("audit15", (op, tier, vt, K), m_name, obj["rel_mean"], obj.get("cert_rel_mean"))
        c_fx = case["comparisons"]["fix_iso_cert"]["by_mode"]["P2_warm"]
        c_wt = case["comparisons"]["wt"]["by_mode"]["P2_warm"]
        c_si = case["comparisons"]["si"]["by_mode"]["P2_warm"]
        records["audit15"].append(dict(
            cell=f"{op}|{tier}|{vt}|K={K}", op=op, tier=tier, vtype=vt, K=K,
            rel_fix_over_vp=fx["rel_mean"] / vp["rel_mean"],
            cert_fix_over_vp=fx["cert_rel_mean"] / vp["cert_rel_mean"],
            rel_wt_over_vp=wt["rel_mean"] / vp["rel_mean"],
            rel_si_over_vp=si["rel_mean"] / vp["rel_mean"],
            fix_verdict_P2w=c_fx["verdict_vp"],
            fix_wall_sp_P2w=c_fx["wall_speedup_vp"]["paired_median"],
            fix_cpu_sp_P2w=c_fx["cpu_speedup_vp"]["paired_median"],
            wt_verdict_P2w=c_wt["verdict_vp"],
            wt_wall_sp_P2w=c_wt["wall_speedup_vp"]["paired_median"],
            si_verdict_P2w=c_si["verdict_vp"],
            si_wall_sp_P2w=c_si["wall_speedup_vp"]["paired_median"],
        ))

    # Audit 16
    for ck, case in d16["cases"].items():
        op, tier, vt, K = case["op_name"], case["tier"], case["vtype"], int(case["K"])
        m = case["methods"]
        vp, fx, wt, si = m["vp"], m["fix_iso_cert"], m["wt"], m["si"]
        for m_name, obj in (("vp", vp), ("fix_iso_cert", fx), ("wt", wt), ("si", si)):
            _add("audit16", (op, tier, vt, K), m_name, obj["rel_mean"], obj.get("cert_rel_mean"))
        c_fx = case["comparisons"]["fix_iso_cert"]["by_mode"]["P2_warm"]
        c_wt = case["comparisons"]["wt"]["by_mode"]["P2_warm"]
        c_si = case["comparisons"]["si"]["by_mode"]["P2_warm"]
        records["audit16"].append(dict(
            cell=f"{op}|{tier}|{vt}|K={K}", op=op, tier=tier, vtype=vt, K=K,
            rel_fix_over_vp=fx["rel_mean"] / vp["rel_mean"],
            cert_fix_over_vp=fx["cert_rel_mean"] / vp["cert_rel_mean"],
            rel_wt_over_vp=wt["rel_mean"] / vp["rel_mean"],
            rel_si_over_vp=si["rel_mean"] / vp["rel_mean"],
            fix_verdict_P2w=c_fx["verdict_vp"],
            fix_wall_sp_P2w=c_fx["wall_speedup_vp"]["paired_median"],
            fix_cpu_sp_P2w=c_fx["cpu_speedup_vp"]["paired_median"],
            wt_verdict_P2w=c_wt["verdict_vp"],
            wt_wall_sp_P2w=c_wt["wall_speedup_vp"]["paired_median"],
            si_verdict_P2w=c_si["verdict_vp"],
            si_wall_sp_P2w=c_si["wall_speedup_vp"]["paired_median"],
        ))

    # Earlier JSON: repro_envelope axis4 ilu_1e3_f10 (same ILU params as Audits 14-16)
    if d_repro and "axis4_precond_sensitivity" in d_repro:
        for ck, cdata in d_repro["axis4_precond_sensitivity"]["cells"].items():
            op, tier, vt = ck.split("|")
            K = int(cdata["K"])
            r = cdata["runs"].get("ilu_1e3_f10", {})
            for m_name in ("vp", "fix_iso_cert"):
                if m_name in r:
                    _add("repro_axis4_ilu1e3", (op, tier, vt, K), m_name, r[m_name]["rel_mean"], r[m_name].get("cert_rel_mean"))

    # Earlier JSON: zero_oracle (note: uses ilu drop_tol=1e-2, fill_factor=5 -> expected different!)
    zero_oracle_overlap = []
    if d_zero and "cells" in d_zero:
        for ck, cdata in d_zero["cells"].items():
            op, tier, vt = ck.split("|")
            for K_str, blk in cdata.get("P2", {}).items():
                K = int(K_str)
                key = (op, tier, vt, K)
                if key in by_cell and "audit14" in by_cell[key] and "vp" in blk:
                    r14 = by_cell[key]["audit14"]["vp"]["rel_mean"]
                    rz = blk["vp"]["rel_mean"]
                    zero_oracle_overlap.append(dict(
                        cell=f"{op}|{tier}|{vt}|K={K}",
                        audit14_vp_rel=r14,
                        zero_oracle_vp_rel=rz,
                        rel_diff=abs(r14 - rz) / max(r14, 1e-30),
                        note="Expected difference: zero_oracle used ILU(1e-2, f=5) vs Audits 14-16 ILU(1e-3, f=10)",
                    ))

    # Cross-audit deterministic consistency across Audits 14, 15, 16, and repro_axis4_ilu1e3
    cross_audit_diffs = []
    max_rel_diff_14_15_16 = 0.0
    max_cert_diff_14_15_16 = 0.0
    n_overlapping_pairs = 0
    for key, aud_map in sorted(by_cell.items()):
        auds = [a for a in ("audit14", "audit15", "audit16", "repro_axis4_ilu1e3") if a in aud_map]
        if len(auds) < 2:
            continue
        base_a = auds[0]
        for other_a in auds[1:]:
            for m_name in ("vp", "fix_iso_cert", "wt", "si"):
                if m_name in aud_map[base_a] and m_name in aud_map[other_a]:
                    n_overlapping_pairs += 1
                    r1 = aud_map[base_a][m_name]["rel_mean"]
                    r2 = aud_map[other_a][m_name]["rel_mean"]
                    rd = abs(r1 - r2) / max(abs(r1), 1e-30)
                    c1 = aud_map[base_a][m_name]["cert_rel_mean"]
                    c2 = aud_map[other_a][m_name]["cert_rel_mean"]
                    cd = 0.0 if (c1 is None or c2 is None) else abs(c1 - c2) / max(abs(c1), 1e-30)
                    if base_a in ("audit14", "audit15", "audit16") and other_a in ("audit14", "audit15", "audit16"):
                        max_rel_diff_14_15_16 = max(max_rel_diff_14_15_16, rd)
                        max_cert_diff_14_15_16 = max(max_cert_diff_14_15_16, cd)
                    if rd > 1e-12 or cd > 1e-12:
                        cross_audit_diffs.append(dict(
                            cell=f"{key[0]}|{key[1]}|{key[2]}|K={key[3]}",
                            pair=f"{base_a}_vs_{other_a}",
                            method=m_name,
                            rel1=r1, rel2=r2, rel_diff=rd,
                            cert1=c1, cert2=c2, cert_diff=cd,
                        ))

    # Summarize fairness flags
    summary_fairness = {}
    for aname, recs in records.items():
        vk = "fix_verdict" if aname == "audit14" else "fix_verdict_P2w"
        wk = "wt_verdict" if aname == "audit14" else "wt_verdict_P2w"
        sk = "si_verdict" if aname == "audit14" else "si_verdict_P2w"
        vp_wins_fix = [r for r in recs if r[vk] == "WIN"]
        vp_wins_fix_tight_cert = [r for r in vp_wins_fix if r["cert_fix_over_vp"] < 0.95]
        wt_violations = [r for r in recs if r["rel_wt_over_vp"] > 1.0 + 1e-12]
        si_violations = [r for r in recs if r["rel_si_over_vp"] > 1.0 + 1e-12]
        wt_oversolve_lt_0_1_and_beats_vp = [r for r in recs if r["rel_wt_over_vp"] < 0.1 and r[wk] == "LOSS"]
        si_oversolve_lt_0_1_and_beats_vp = [r for r in recs if r["rel_si_over_vp"] < 0.1 and r[sk] == "LOSS"]
        summary_fairness[aname] = dict(
            n_cells=len(recs),
            vp_wins_vs_fix=len(vp_wins_fix),
            vp_wins_vs_fix_where_cert_fix_lt_0_95_vp=[
                dict(cell=r["cell"], cert_fix_over_vp=r["cert_fix_over_vp"], rel_fix_over_vp=r["rel_fix_over_vp"])
                for r in vp_wins_fix_tight_cert
            ],
            wt_strict_iso_violations=len(wt_violations),
            si_strict_iso_violations=len(si_violations),
            wt_severe_oversolve_lt_0_1_beating_vp_count=len(wt_oversolve_lt_0_1_and_beats_vp),
            si_severe_oversolve_lt_0_1_beating_vp_count=len(si_oversolve_lt_0_1_and_beats_vp),
            min_cert_fix_over_vp=min(r["cert_fix_over_vp"] for r in recs),
            max_cert_fix_over_vp=max(r["cert_fix_over_vp"] for r in recs),
            min_rel_fix_over_vp=min(r["rel_fix_over_vp"] for r in recs),
            max_rel_fix_over_vp=max(r["rel_fix_over_vp"] for r in recs),
        )

    # Note on cross-P storage in Audits 15 & 16
    cross_p_storage_note = (
        "Audits #15 and #16 store rel_mean and cert_rel_mean once per (case, method) "
        "(verified across modes during execution in Audit #15/#16, but not persisted separately per P1/P2_warm/P2_cold in JSON). "
        "Audit #14 stores P2 only. Live P1 vs P2_warm bit-consistency is verified in Check 4."
    )

    return dict(
        fairness_summary=summary_fairness,
        detailed_records=records,
        cross_audit_consistency=dict(
            n_overlapping_method_pairs_checked=n_overlapping_pairs,
            max_rel_diff_across_14_15_16=max_rel_diff_14_15_16,
            max_cert_diff_across_14_15_16=max_cert_diff_14_15_16,
            n_drifts_gt_1e12=len(cross_audit_diffs),
            drifts=cross_audit_diffs,
            zero_oracle_overlap_count=len(zero_oracle_overlap),
            zero_oracle_overlap_sample=zero_oracle_overlap[:5],
            cross_p_storage_note=cross_p_storage_note,
        ),
    )


# ===========================================================================
# CHECK 3: REPEAT-LEVEL STABILITY, OUTLIER & PAIRED EFF_CORES CONTENTION AUDIT
# ===========================================================================

def audit_stability_and_contention(d14, d15, d16):
    jitter_flags = {"audit14": [], "audit15": [], "audit16": []}
    ec_asymmetry_flags = {"audit14": [], "audit15": [], "audit16": []}
    jitter_stats = {}
    ec_stats = {}

    def _analyze_run(aname, loc, aw, ac):
        aw = np.asarray(aw, dtype=float)
        ac = np.asarray(ac, dtype=float)
        w_mm = float(np.max(aw) / np.min(aw))
        w_iqr_r = _iqr(aw) / float(np.median(aw))
        c_mm = float(np.max(ac) / np.min(ac))
        c_iqr_r = _iqr(ac) / float(np.median(ac))
        rec = dict(loc=loc, wall_max_min=w_mm, wall_iqr_over_med=w_iqr_r,
                   cpu_max_min=c_mm, cpu_iqr_over_med=c_iqr_r)
        if w_mm > 1.25:
            jitter_flags[aname].append(rec)
        return rec

    def _analyze_ec_pair(aname, loc, ec_c, ec_v):
        mm = abs(ec_c - ec_v) / max(ec_c, ec_v, 1e-12)
        rec = dict(loc=loc, ec_comp=ec_c, ec_vp=ec_v, rel_mismatch=mm)
        if mm > 0.15:
            ec_asymmetry_flags[aname].append(rec)
        return rec

    # Audit 14
    a14_runs, a14_ecs = [], []
    for ck, cell in d14["cells"].items():
        for K_str in ("1", "8", "32"):
            blk = cell["P2"][K_str]
            for m in ("vp", "fix_iso_cert", "wt", "si"):
                a14_runs.append(_analyze_run("audit14", f"{ck}|K={K_str}|{m}", blk[m]["all_ms"], blk[m]["all_cpu_ms"]))
            ec_v = blk["vp"]["eff_cores"]
            for c in ("fix_iso_cert", "wt", "si"):
                a14_ecs.append(_analyze_ec_pair("audit14", f"{ck}|K={K_str}|{c}_vs_vp", blk[c]["eff_cores"], ec_v))

    # Audit 15
    a15_runs, a15_ecs = [], []
    for ck, case in d15["cases"].items():
        for em in ("P1", "P2_warm", "P2_cold"):
            for m in ("vp", "fix_iso_cert", "wt", "si"):
                rec = case["methods"][m][em]
                a15_runs.append(_analyze_run("audit15", f"{ck}|{em}|{m}", rec["all_wall_ms"], rec["all_cpu_ms"]))
            ec_v = case["methods"]["vp"][em]["eff_cores"]
            for c in ("fix_iso_cert", "wt", "si"):
                # Skip SI at K=1 on P2 for eff_cores asymmetry? Keep all, annotate K=1
                ec_c = case["methods"][c][em]["eff_cores"]
                a15_ecs.append(_analyze_ec_pair("audit15", f"{ck}|{em}|{c}_vs_vp", ec_c, ec_v))

    # Audit 16
    a16_runs, a16_ecs = [], []
    for ck, case in d16["cases"].items():
        for em in case["exec_modes"]:
            for m in ("vp", "fix_iso_cert", "wt", "si"):
                rec = case["methods"][m][em]
                a16_runs.append(_analyze_run("audit16", f"{ck}|{em}|{m}", rec["all_wall_ms"], rec["all_cpu_ms"]))
            ec_v = case["methods"]["vp"][em]["eff_cores"]
            for c in ("fix_iso_cert", "wt", "si"):
                ec_c = case["methods"][c][em]["eff_cores"]
                a16_ecs.append(_analyze_ec_pair("audit16", f"{ck}|{em}|{c}_vs_vp", ec_c, ec_v))

    for aname, runs, ecs in (
        ("audit14", a14_runs, a14_ecs),
        ("audit15", a15_runs, a15_ecs),
        ("audit16", a16_runs, a16_ecs),
    ):
        jitter_stats[aname] = dict(
            total_runs=len(runs),
            n_wall_max_min_gt_1_25=len(jitter_flags[aname]),
            max_wall_max_min=max(r["wall_max_min"] for r in runs),
            median_wall_max_min=float(np.median([r["wall_max_min"] for r in runs])),
            max_cpu_max_min=max(r["cpu_max_min"] for r in runs),
            median_cpu_max_min=float(np.median([r["cpu_max_min"] for r in runs])),
            flagged_runs=sorted(jitter_flags[aname], key=lambda x: -x["wall_max_min"])[:15],
        )
        ec_stats[aname] = dict(
            total_pairs=len(ecs),
            n_ec_mismatch_gt_0_15=len(ec_asymmetry_flags[aname]),
            max_ec_mismatch=max(r["rel_mismatch"] for r in ecs),
            median_ec_mismatch=float(np.median([r["rel_mismatch"] for r in ecs])),
            flagged_pairs=sorted(ec_asymmetry_flags[aname], key=lambda x: -x["rel_mismatch"])[:15],
        )

    # Audit 16 scorecard sensitivity: CPU-only vs Wall-only vs Dual Wall+CPU
    a16_scorecards = {
        rule: {
            tier: {
                c: {em: {k: 0 for k in ("WIN", "LOSS", "TIE")} for em in ("P1", "P2_warm")}
                for c in ("fix_iso_cert", "wt", "si")
            }
            for tier in ("lo", "hi")
        }
        for rule in ("cpu_only", "wall_only", "dual_wall_and_cpu")
    }
    a16_verdict_disagreements = []

    for ck, case in d16["cases"].items():
        tier = case["tier"]
        vp_m = case["methods"]["vp"]
        for c in ("fix_iso_cert", "wt", "si"):
            comp_m = case["methods"][c]
            iso_ok = True if c == "fix_iso_cert" else (comp_m["rel_mean"] <= vp_m["rel_mean"] * (1.0 + 1e-12))
            nc_ok = (vp_m["nc"] == 0 and comp_m["nc"] == 0)
            for em in ("P1", "P2_warm"):
                wsp = float(np.median(np.asarray(comp_m[em]["all_wall_ms"]) / np.asarray(vp_m[em]["all_wall_ms"])))
                csp = float(np.median(np.asarray(comp_m[em]["all_cpu_ms"]) / np.asarray(vp_m[em]["all_cpu_ms"])))
                v_cpu = _verdict_single(csp, iso_ok, nc_ok)
                v_wall = _verdict_single(wsp, iso_ok, nc_ok)
                v_dual = _verdict_dual(wsp, csp, iso_ok, nc_ok)
                a16_scorecards["cpu_only"][tier][c][em][v_cpu] += 1
                a16_scorecards["wall_only"][tier][c][em][v_wall] += 1
                a16_scorecards["dual_wall_and_cpu"][tier][c][em][v_dual] += 1
                if not (v_cpu == v_wall == v_dual):
                    a16_verdict_disagreements.append(dict(
                        case=ck, comp=c, mode=em,
                        wall_sp=wsp, cpu_sp=csp,
                        v_cpu=v_cpu, v_wall=v_wall, v_dual=v_dual,
                    ))

    return dict(
        jitter_stats=jitter_stats,
        eff_cores_asymmetry_stats=ec_stats,
        audit16_scorecard_sensitivity=a16_scorecards,
        audit16_verdict_disagreements=a16_verdict_disagreements,
    )


# ===========================================================================
# CHECK 4: TARGETED LIVE SPOT-CHECK (<= 60s) ON U1/U3 CERT_REL ASYMMETRY
# ===========================================================================

_SPOT_SHARED = {}


def _rusage_self_s():
    rs = resource.getrusage(resource.RUSAGE_SELF)
    return float(rs.ru_utime + rs.ru_stime)


def _spot_worker_real(args):
    t0 = time.perf_counter()
    ru0 = _rusage_self_s()
    shifts_sub, w_sub, tols_sub, K = args
    A = _SPOT_SHARED["A"]
    U = _SPOT_SHARED["U"][:K]
    N = A.shape[0]
    I_sp = sp.eye(N, format="csc")
    acc_wy = np.zeros(K, dtype=np.float64)
    post_noise = np.zeros(K, dtype=np.float64)
    nc = 0
    for sj, wj, tol_r in zip(shifts_sub, w_sub, tols_sub):
        M = (A + float(sj) * I_sp).tocsc()
        ilu = spla.spilu(M, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR)
        A_op = spla.LinearOperator((N, N), matvec=M.dot)
        M_op = spla.LinearOperator((N, N), matvec=ilu.solve)
        aw = abs(float(wj))
        for k in range(K):
            u = U[k]
            x, info = spla.gmres(A_op, u, M=M_op, rtol=tol_r, atol=0.0, restart=30, maxiter=200)
            if info != 0:
                nc += 1
            r = u - M @ x
            acc_wy[k] += wj * float(sj * (np.dot(u, x) + np.dot(x, r)))
            post_noise[k] += aw * float(np.dot(r, r))
    return acc_wy, post_noise, nc, (_rusage_self_s() - ru0) * 1000.0, (time.perf_counter() - t0) * 1000.0


def _eval_real_once(A, U, q_exact, shifts, weights, tols, K, mode_exec, pool=None):
    t0 = time.perf_counter()
    ru0 = _rusage_self_s()
    if mode_exec == "P1":
        acc, pnoise, nc, w_cpu, w_wall = _spot_worker_real((shifts, weights, tols, K))
        cpu_ms = (_rusage_self_s() - ru0) * 1000.0
    else:
        buckets = blind_alt_buckets(len(shifts), 2)
        tasks = [([shifts[i] for i in b], [weights[i] for i in b], [tols[i] for i in b], K) for b in buckets]
        res = pool.map(_spot_worker_real, tasks)
        acc = sum(r[0] for r in res)
        pnoise = sum(r[1] for r in res)
        nc = sum(r[2] for r in res)
        cpu_ms = (_rusage_self_s() - ru0) * 1000.0 + sum(r[3] for r in res)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    q_hat = 1.0 - acc
    rel_err = np.abs(q_hat - q_exact[:K]) / np.maximum(np.abs(q_exact[:K]), 1e-15)
    cert_rel = pnoise / np.maximum(np.abs(q_hat), 1e-15)
    return dict(
        wall_ms=wall_ms,
        cpu_ms=cpu_ms,
        rel_mean=float(np.mean(rel_err)),
        cert_rel_mean=float(np.mean(cert_rel)),
        nc=int(nc),
    )


def run_targeted_live_spot_check():
    """Calibrate fix_iso_cert a-posteriori cert_rel strictly within [0.99, 1.01] x cert_rel_vp
    on the U1/U3 cells where cert_rel_fix / cert_rel_vp < 0.95, and test whether vp's wins survive!
    Also verifies live P1 vs P2_warm bit-consistency of rel_mean & cert_rel_mean.
    """
    t_start = time.perf_counter()
    targets = [
        # (op_name, tier, delta, vtype, K)
        ("U1_3D_Channels_16x16x16", "lo", 2e-4, "white_noise", 32),
        ("U1_3D_Channels_16x16x16", "hi", 1e-5, "lowfreq", 8),
        ("U3_2D_Clustered_Islands_50x50", "lo", 2e-4, "white_noise", 8),
    ]
    fork_ctx = mp.get_context("fork")
    results = []

    op_cache = {}
    for op_name, tier, delta, vtype, K in targets:
        if op_name not in op_cache:
            A, nx = build_op(op_name)
            lu_exact = spla.splu((A + sp.eye(A.shape[0], format="csc")).tocsc())
            op_cache[op_name] = (A, nx, lu_exact)
        A, nx, lu_exact = op_cache[op_name]
        _, U_all = make_probes(op_name, A, nx, lu_exact, vtype, n_probes=32)
        U = U_all[:K]
        q_exact = np.array([exact_quadform_reference(lu_exact, U[k], T=1.0, s0=1.0) for k in range(K)], dtype=np.float64)
        fix_rule = design_fixed_minimax(delta)
        lam_max_g = float(np.max(np.asarray(np.abs(A).sum(axis=1)).ravel()))
        c_cost = np.sqrt(1.0 + lam_max_g / (fix_rule["s"] + 1.0))
        vp_rule = design_matched_vp_from_fixed(fix_rule, c_cost)

        shifts = [float(s) for s in fix_rule["s"]]
        weights = [float(w) for w in fix_rule["w"]]
        vp_tols = [max(1e-13, min(0.5, math.sqrt(float(ej)))) for ej in vp_rule["eps"]]
        fix_base_tols = [max(1e-13, min(0.5, math.sqrt(float(ej)))) for ej in fix_rule["eps"]]

        _SPOT_SHARED["A"] = A
        _SPOT_SHARED["U"] = U

        with fork_ctx.Pool(processes=2) as pool:
            # 1. Measure baseline vp & fix on P1 and P2_warm to check P1 vs P2_warm bit-consistency
            vp_p1 = _eval_real_once(A, U, q_exact, shifts, weights, vp_tols, K, "P1")
            vp_p2_0 = _eval_real_once(A, U, q_exact, shifts, weights, vp_tols, K, "P2_warm", pool)
            p1_p2_rel_diff = abs(vp_p1["rel_mean"] - vp_p2_0["rel_mean"]) / max(vp_p1["rel_mean"], 1e-30)
            p1_p2_cert_diff = abs(vp_p1["cert_rel_mean"] - vp_p2_0["cert_rel_mean"]) / max(vp_p1["cert_rel_mean"], 1e-30)

            target_cert = vp_p2_0["cert_rel_mean"]
            fx_base_0 = _eval_real_once(A, U, q_exact, shifts, weights, fix_base_tols, K, "P2_warm", pool)

            # 2. Bisect uniform multiplier alpha >= 1.0 on fix_base_tols so cert_rel_fix in [0.99, 1.01] * target_cert
            # (or closest achievable discrete GMRES iteration step)
            lo_a, hi_a = 1.0, 1.5
            best_alpha = 1.0
            best_cert = fx_base_0["cert_rel_mean"]
            best_rel = fx_base_0["rel_mean"]
            best_err = abs(best_cert / target_cert - 1.0)
            # Bracket upper bound
            for _ in range(4):
                tols_hi = [max(1e-13, min(0.5, t * hi_a)) for t in fix_base_tols]
                res_hi = _eval_real_once(A, U, q_exact, shifts, weights, tols_hi, K, "P2_warm", pool)
                err_hi = abs(res_hi["cert_rel_mean"] / target_cert - 1.0)
                if err_hi < best_err:
                    best_err, best_alpha, best_cert, best_rel = err_hi, hi_a, res_hi["cert_rel_mean"], res_hi["rel_mean"]
                if res_hi["cert_rel_mean"] >= target_cert:
                    break
                hi_a *= 1.5

            # 6 bisection steps (fast!)
            for _ in range(6):
                mid_a = 0.5 * (lo_a + hi_a)
                tols_m = [max(1e-13, min(0.5, t * mid_a)) for t in fix_base_tols]
                res_m = _eval_real_once(A, U, q_exact, shifts, weights, tols_m, K, "P2_warm", pool)
                ratio_m = res_m["cert_rel_mean"] / target_cert
                err_m = abs(ratio_m - 1.0)
                if err_m < best_err:
                    best_err, best_alpha, best_cert, best_rel = err_m, mid_a, res_m["cert_rel_mean"], res_m["rel_mean"]
                if 0.99 <= ratio_m <= 1.01:
                    break
                if ratio_m < 1.0:
                    lo_a = mid_a
                else:
                    hi_a = mid_a

            fix_cal_tols = [max(1e-13, min(0.5, t * best_alpha)) for t in fix_base_tols]

            # 3. Interleaved 3-repeat P2_warm timing: vp vs fix_base vs fix_calibrated
            vp_w, vp_c = [], []
            fxb_w, fxb_c = [], []
            fxc_w, fxc_c = [], []
            for rep in range(3):
                r_vp = _eval_real_once(A, U, q_exact, shifts, weights, vp_tols, K, "P2_warm", pool)
                r_fb = _eval_real_once(A, U, q_exact, shifts, weights, fix_base_tols, K, "P2_warm", pool)
                r_fc = _eval_real_once(A, U, q_exact, shifts, weights, fix_cal_tols, K, "P2_warm", pool)
                vp_w.append(r_vp["wall_ms"]); vp_c.append(r_vp["cpu_ms"])
                fxb_w.append(r_fb["wall_ms"]); fxb_c.append(r_fb["cpu_ms"])
                fxc_w.append(r_fc["wall_ms"]); fxc_c.append(r_fc["cpu_ms"])

            base_wsp = float(np.median(np.asarray(fxb_w) / np.asarray(vp_w)))
            base_csp = float(np.median(np.asarray(fxb_c) / np.asarray(vp_c)))
            cal_wsp = float(np.median(np.asarray(fxc_w) / np.asarray(vp_w)))
            cal_csp = float(np.median(np.asarray(fxc_c) / np.asarray(vp_c)))

            results.append(dict(
                case=f"{tier}|{op_name}|{vtype}|K={K}",
                p1_vs_p2_rel_diff=p1_p2_rel_diff,
                p1_vs_p2_cert_diff=p1_p2_cert_diff,
                vp_cert_rel=target_cert,
                vp_rel_mean=vp_p2_0["rel_mean"],
                fix_base_cert_over_vp=fx_base_0["cert_rel_mean"] / target_cert,
                fix_base_rel_over_vp=fx_base_0["rel_mean"] / vp_p2_0["rel_mean"],
                fix_base_wall_sp=base_wsp,
                fix_base_cpu_sp=base_csp,
                fix_base_verdict=_verdict_dual(base_wsp, base_csp, True, True),
                calibrated_alpha=best_alpha,
                fix_cal_cert_over_vp=best_cert / target_cert,
                fix_cal_rel_over_vp=best_rel / vp_p2_0["rel_mean"],
                fix_cal_wall_sp=cal_wsp,
                fix_cal_cpu_sp=cal_csp,
                fix_cal_verdict=_verdict_dual(cal_wsp, cal_csp, True, True),
            ))

    return dict(
        elapsed_seconds=time.perf_counter() - t_start,
        spot_checks=results,
    )


def main():
    t0 = time.perf_counter()
    with open(BASE_DIR / "v7_cross_op_iso_e2e_results.json") as f:
        d14 = json.load(f)
    with open(BASE_DIR / "v7_cross_case_real_parallel_results.json") as f:
        d15 = json.load(f)
    with open(BASE_DIR / "v7_cross_case_parallel_recheck_results.json") as f:
        d16 = json.load(f)
    with open(BASE_DIR / "v7_repro_envelope_results.json") as f:
        d_repro = json.load(f)
    with open(BASE_DIR / "v7_zero_oracle_e2e_results.json") as f:
        d_zero = json.load(f)
    with open(BASE_DIR / "v7_clean_parallel_results.json") as f:
        d_clean = json.load(f)

    c1_14 = recompute_audit14(d14)
    c1_15 = recompute_audit15(d15)
    c1_16 = recompute_audit16(d16)

    c2 = audit_iso_fairness_and_consistency(d14, d15, d16, d_repro, d_zero, d_clean)
    c3 = audit_stability_and_contention(d14, d15, d16)
    c4 = run_targeted_live_spot_check()

    out = dict(
        audit_id="Audit #17 (Iso-Accuracy Parallel Raw-Data Forensic Audit)",
        date="2026-12-16",
        total_wall_seconds=time.perf_counter() - t0,
        check1_raw_array_integrity=dict(audit14=c1_14, audit15=c1_15, audit16=c1_16),
        check2_iso_fairness_and_consistency=c2,
        check3_stability_and_contention=c3,
        check4_targeted_live_spot_check=c4,
    )

    out_path = BASE_DIR / "v7_iso_parallel_rawdata_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Saved {out_path} in {out['total_wall_seconds']:.2f}s")
    print("\n=== CHECK 1 SUMMARY ===")
    for k in ("audit14", "audit15", "audit16"):
        r = out["check1_raw_array_integrity"][k]
        print(f"  {k}: checks={r['checks_performed']}, num_mismatches={r['numeric_mismatches_count']}, "
              f"missing={r['missing_fields_count']}, non_finite={r['non_finite_count']}, "
              f"tally_disc={r['tally_discrepancies_count']}")

    print("\n=== CHECK 2 FAIRNESS & CONSISTENCY SUMMARY ===")
    for k, v in c2["fairness_summary"].items():
        print(f"  {k}: vp_wins_vs_fix={v['vp_wins_vs_fix']}, tight_cert_wins={len(v['vp_wins_vs_fix_where_cert_fix_lt_0_95_vp'])}, "
              f"wt_viol={v['wt_strict_iso_violations']}, si_viol={v['si_strict_iso_violations']}, "
              f"wt_oversolve<0.1_beating_vp={v['wt_severe_oversolve_lt_0_1_beating_vp_count']}, "
              f"si_oversolve<0.1_beating_vp={v['si_severe_oversolve_lt_0_1_beating_vp_count']}")
    cc = c2["cross_audit_consistency"]
    print(f"  cross_audit: pairs={cc['n_overlapping_method_pairs_checked']}, "
          f"max_rel_diff_14_15_16={cc['max_rel_diff_across_14_15_16']:.3e}, "
          f"max_cert_diff_14_15_16={cc['max_cert_diff_across_14_15_16']:.3e}, "
          f"drifts>1e-12={cc['n_drifts_gt_1e12']}")

    print("\n=== CHECK 3 STABILITY & CONTENTION SUMMARY ===")
    for k in ("audit14", "audit15", "audit16"):
        js = c3["jitter_stats"][k]
        es = c3["eff_cores_asymmetry_stats"][k]
        print(f"  {k}: jitter>1.25={js['n_wall_max_min_gt_1_25']}/{js['total_runs']} (max={js['max_wall_max_min']:.3f}, med={js['median_wall_max_min']:.3f}) | "
              f"ec_asym>0.15={es['n_ec_mismatch_gt_0_15']}/{es['total_pairs']} (max={es['max_ec_mismatch']:.3f}, med={es['median_ec_mismatch']:.3f})")
    print(f"  Audit 16 verdict disagreements (CPU vs Wall vs Dual): {len(c3['audit16_verdict_disagreements'])}")
    for d in c3["audit16_verdict_disagreements"]:
        print("   ", d)

    print("\n=== CHECK 4 LIVE SPOT-CHECK ===")
    print(f"  elapsed={c4['elapsed_seconds']:.2f}s")
    for s in c4["spot_checks"]:
        print(f"  {s['case']}: P1vsP2 rel_diff={s['p1_vs_p2_rel_diff']:.2e}, cert_diff={s['p1_vs_p2_cert_diff']:.2e}")
        print(f"    BASE: cert_fix/vp={s['fix_base_cert_over_vp']:.4f}, rel_fix/vp={s['fix_base_rel_over_vp']:.4f}, "
              f"wall={s['fix_base_wall_sp']:.3f}x, cpu={s['fix_base_cpu_sp']:.3f}x -> {s['fix_base_verdict']}")
        print(f"    CAL (alpha={s['calibrated_alpha']:.4f}): cert_fix/vp={s['fix_cal_cert_over_vp']:.4f}, "
              f"rel_fix/vp={s['fix_cal_rel_over_vp']:.4f}, wall={s['fix_cal_wall_sp']:.3f}x, cpu={s['fix_cal_cpu_sp']:.3f}x -> {s['fix_cal_verdict']}")


if __name__ == "__main__":
    main()
