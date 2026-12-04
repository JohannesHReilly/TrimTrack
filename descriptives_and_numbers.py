#!/usr/bin/env python3
"""
descriptives_and_numbers.py
"""

from __future__ import annotations

import importlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_val = importlib.import_module("roc_analysis_validation")   
alpha_rows = _val.alpha_rows
roc_from_scores = _val.roc_from_scores
auc_of = _val.auc_of
youden_alpha = _val.youden_alpha
pick_best = _val.pick_best

MODEL = "sqrt"
METHODS = ("dti", "csd")
PARAM_LABEL = {"dti": "FA", "csd": "amplitude"}
DEFAULT_SETTING = {"dti": (0.20, 20.0), "csd": (0.10, 20.0)}
CURRENTS_FOR_RADIUS = (5, 15)          
CSD_CONVERGE_FROM_REF = 60             
DTI_PLATEAU_FROM_REF = 70              
MAX_CURRENT = 15                       

_lines: list[str] = []


def say(text: str = "") -> None:
    print(text)
    _lines.append(text)


def header(text: str) -> None:
    say("")
    say("=" * 78)
    say(text)
    say("=" * 78)


def fmt_setting(method, pv, ref):
    return f"{method.upper()} {PARAM_LABEL[method]} {pv:.2f} / refinement {ref / 100:.1f}"


# --------------------------------------------------------------------------
# A. Cohort and DES points
# --------------------------------------------------------------------------

def des_points(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["patient", "stim_index"]
    n_var = df.groupby(keys)[["strength", "valence"]].nunique()
    bad = n_var[(n_var > 1).any(axis=1)]
    if len(bad):
        say(f"⚠️ {len(bad)} DES point(s) have different strength/valence across tracts:")
        say(bad.to_string())
    pts = df.drop_duplicates(keys)[keys + ["strength", "valence", "muscle"]]
    has = df.groupby("patient")["method"].agg(lambda m: set(m))
    pts = pts.assign(has_dti=pts["patient"].map(lambda p: "dti" in has[p]),
                     has_csd=pts["patient"].map(lambda p: "csd" in has[p]))
    return pts.sort_values(keys).reset_index(drop=True)


def describe_points(pts: pd.DataFrame, label: str) -> None:
    if pts.empty:
        say(f"\n{label}: no patients")
        return
    per_pat = pts.groupby("patient").size()
    pos = pts[pts["valence"] == "p"]
    neg = pts[pts["valence"] == "n"]
    say(f"\n{label}")
    say(f"   Patients:                      {pts['patient'].nunique()}")
    say(f"   DES points:                    {len(pts)}  "
        f"(per patient median {per_pat.median():g}, range {per_pat.min()}–{per_pat.max()}; "
        f"mean {per_pat.mean():.1f})")
    say(f"   MEP-evoking (positive):        {len(pos)}")
    say(f"   non-MEP-evoking (negative):    {len(neg)}")
    q1, med, q3 = pos["strength"].quantile([0.25, 0.5, 0.75])
    say(f"   Minimum MEP-evoking current:   median {med:g} mA (IQR {q1:g}–{q3:g}; "
        f"range {pos['strength'].min():g}–{pos['strength'].max():g})")
    n15 = (neg["strength"] >= MAX_CURRENT).sum()
    say(f"   Negative points at {MAX_CURRENT} mA:       {n15}/{len(neg)} "
        f"({100 * n15 / len(neg):.0f} %); currents of the others: "
        f"{sorted(neg.loc[neg['strength'] < MAX_CURRENT, 'strength'].tolist())}")
    say(f"   Patients with only positive / only negative points: "
        f"{(pts.groupby('patient')['valence'].apply(lambda v: (v == 'p').all())).sum()} / "
        f"{(pts.groupby('patient')['valence'].apply(lambda v: (v == 'n').all())).sum()}")


def section_a(df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    header("A. Cohort and DES points")
    tracts = df.drop_duplicates(["patient", "method", "param_value", "refinement_pct"])
    per_pat = tracts.groupby(["patient", "method"]).size().unstack(fill_value=0)
    say("Tractographies per patient and method (from distances_long.csv):")
    say(per_pat.to_string())
    say(f"Total tractographies: {len(tracts)}   "
        f"(DTI {(tracts['method'] == 'dti').sum()}, CSD {(tracts['method'] == 'csd').sum()})")
    if "frame_of_reference_match" in df.columns:
        # tract labels are not unique across patients: count per (patient, tract)
        fm = df.drop_duplicates(["patient", "tract"])["frame_of_reference_match"].astype(str).value_counts()
        say(f"Frame of Reference match (per tract file): {fm.to_dict()}")
    miss = [p for p in per_pat.index if (per_pat.loc[p] == 0).any()]
    say(f"Patients missing a method: {miss if miss else 'none'}")

    pts = des_points(df)
    pts.to_csv(os.path.join(out_dir, "des_points.csv"), index=False)
    describe_points(pts, "All patients")
    describe_points(pts[pts["has_dti"]], "Patients with DTI (= DTI analyses)")
    describe_points(pts[pts["has_csd"]], "Patients with CSD (= CSD analyses)")
    return pts


# --------------------------------------------------------------------------
# B. Table 1
# --------------------------------------------------------------------------

def section_b(df, roc3, jk, out_dir) -> pd.DataFrame:
    header("B. Table 1 (sqrt model) with cross-checks between scripts 3 and 4")
    keys = ["method", "param_value", "refinement_pct"]
    r3 = roc3[roc3["model"] == MODEL].rename(columns={"AUC": "AUC_script3", "best_alpha": "alpha_script3"})
    j4 = jk[jk["model"] == MODEL].rename(columns={"AUC_full": "AUC_script4", "alpha_full": "alpha_script4"})
    t = j4[keys + ["AUC_script4", "CI_low", "CI_high", "SE", "n_folds", "alpha_script4"]].merge(
        r3[keys + ["n_patients", "n_stim_points", "n_positive", "n_negative", "AUC_script3",
                   "alpha_script3", "TP", "FP", "TN", "FN",
                   "sensitivity", "specificity", "PPV", "NPV"]],
        on=keys, how="outer")

    rec = []
    for _, r in t.iterrows():
        g = df[(df["method"] == r["method"]) & (df["param_value"] == r["param_value"])
               & (df["refinement_pct"] == r["refinement_pct"])]
        sc = alpha_rows(g, MODEL)
        lab = g["valence"].eq("p").to_numpy()
        roc = roc_from_scores(sc, lab)
        a = youden_alpha(roc)
        pred = sc <= a
        rec.append({"alpha_rec": a, "AUC_rec": auc_of(roc),
                    "TP_rec": int((pred & lab).sum()), "FP_rec": int((pred & ~lab).sum()),
                    "TN_rec": int((~pred & ~lab).sum()), "FN_rec": int((~pred & lab).sum())})
    t = pd.concat([t.reset_index(drop=True), pd.DataFrame(rec)], axis=1)
    t["is_default"] = [DEFAULT_SETTING[m] == (pv, ref)
                       for m, pv, ref in zip(t["method"], t["param_value"], t["refinement_pct"])]
    t = t.sort_values(keys).reset_index(drop=True)
    t.to_csv(os.path.join(out_dir, "table1.csv"), index=False)

    d_auc = (t["AUC_script3"] - t["AUC_script4"]).abs().max()
    d_alpha = (t["alpha_script3"] - t["alpha_script4"]).abs().max()
    say(f"Max |AUC script 3 − AUC script 4|:     {d_auc:.2e}  (should be ~0)")
    say(f"Max |alpha script 3 − alpha script 4|: {d_alpha:.2e}  (should be ~0)")
    say(f"Max |AUC recomputed − AUC script 4|:   {(t['AUC_rec'] - t['AUC_script4']).abs().max():.2e}")
    say(f"Max |alpha recomputed − alpha script 3|: {(t['alpha_rec'] - t['alpha_script3']).abs().max():.2e}")
    mism = t[(t[["TP", "FP", "TN", "FN"]].to_numpy()
              != t[["TP_rec", "FP_rec", "TN_rec", "FN_rec"]].to_numpy()).any(axis=1)]
    if len(mism):
        say(f"{len(mism)} setting(s) where script 3's TP/FP/TN/FN differ from the ROC point at the "
            f"Youden alpha. Script 3 classifies with distance <= alpha * sqrt(I); for the DES point that "
            f"defines alpha, (d / sqrt(I)) * sqrt(I) can come out 1e-15 below d, so that point is counted "
            f"as off-tract. The *_rec columns use alpha_row <= alpha, i.e. the same comparison as the ROC "
            f"curve (and as script 4's cross-validation):")
        say(mism[keys + ["TP", "FP", "TN", "FN", "TP_rec", "FP_rec", "TN_rec", "FN_rec"]].to_string(index=False))
    else:
        say("TP/FP/TN/FN of script 3 match alpha_row <= alpha for every setting.")

    show = t[keys + ["AUC_script4", "CI_low", "CI_high", "alpha_script4", "TP", "FP", "TN", "FN",
                     "sensitivity", "specificity", "PPV", "NPV"]].copy()
    show["refinement_pct"] = show["refinement_pct"] / 100
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        say(show.round(2).to_string(index=False))
    for m in METHODS:
        tm = t[t["method"] == m]
        if len(tm):
            say(f"{m.upper()}: {tm['n_patients'].max()} patients, {tm['n_stim_points'].max()} DES points "
                f"({tm['n_positive'].max()} MEP-evoking)")
    return t


# --------------------------------------------------------------------------
# C. AUC numbers 
# --------------------------------------------------------------------------

def best_setting(tm: pd.DataFrame):
    (pv, ref), n_tied = pick_best({(r.param_value, r.refinement_pct): r.AUC_script4
                                   for r in tm.itertuples()})
    return pv, ref, n_tied


def section_c(t: pd.DataFrame) -> dict:
    header("C. AUC numbers in the text")
    best = {}
    for m in METHODS:
        tm = t[t["method"] == m]
        if tm.empty:
            continue
        say(f"\n{m.upper()}")
        say(f"   AUC range over all settings: {tm['AUC_script4'].min():.3f} – {tm['AUC_script4'].max():.3f}")
        lo = tm.loc[tm["AUC_script4"].idxmin()]
        say(f"   Lowest AUC:  {fmt_setting(m, lo['param_value'], lo['refinement_pct'])}  ({lo['AUC_script4']:.3f})")

        pv, ref, n_tied = best_setting(tm)
        best[m] = (pv, ref)
        b = tm[(tm["param_value"] == pv) & (tm["refinement_pct"] == ref)].iloc[0]
        say(f"   Best (tie rule, {n_tied} setting(s) within {_val.AUC_TIE_TOL}): "
            f"{fmt_setting(m, pv, ref)}")
        say(f"      AUC {b['AUC_script4']:.3f} (95% CI {b['CI_low']:.3f}–{b['CI_high']:.3f}); "
            f"sens {b['sensitivity']:.3f}, spec {b['specificity']:.3f}, PPV {b['PPV']:.3f}, NPV {b['NPV']:.3f}")
        top = tm[tm["AUC_script4"] >= tm["AUC_script4"].max() - _val.AUC_TIE_TOL]
        say("      Tied settings: " + "; ".join(
            f"{r.param_value:.2f}/{r.refinement_pct / 100:.1f} (AUC {r.AUC_script4:.4f})" for r in top.itertuples()))

        dpv, dref = DEFAULT_SETTING[m]
        d = tm[(tm["param_value"] == dpv) & (tm["refinement_pct"] == dref)]
        if len(d):
            d = d.iloc[0]
            say(f"   Default {fmt_setting(m, dpv, dref)}: AUC {d['AUC_script4']:.3f} "
                f"(95% CI {d['CI_low']:.3f}–{d['CI_high']:.3f})")

        n_excl = (tm["CI_low"] > 0.5).sum()
        say(f"   Settings whose 95% CI excludes 0.5: {n_excl} of {len(tm)} "
            f"(highest lower CI bound: {tm['CI_low'].max():.3f})")

        say("   Per threshold (AUC at refinement 0.1 -> 0.9; min–max; full sequence):")
        for pv_, g in tm.groupby("param_value"):
            g = g.sort_values("refinement_pct")
            seq = " ".join(f"{a:.2f}" for a in g["AUC_script4"])
            say(f"      {PARAM_LABEL[m]} {pv_:.2f}: {g['AUC_script4'].iloc[0]:.3f} -> "
                f"{g['AUC_script4'].iloc[-1]:.3f}; range {g['AUC_script4'].min():.3f}–"
                f"{g['AUC_script4'].max():.3f};  [{seq}]")
            diffs = np.diff(g["AUC_script4"].to_numpy())
            say(f"         steps increasing / decreasing / unchanged: "
                f"{(diffs > 0).sum()} / {(diffs < 0).sum()} / {(diffs == 0).sum()}")

        if m == "csd":
            c = tm[tm["refinement_pct"] >= CSD_CONVERGE_FROM_REF]
            say(f"   Refinement >= {CSD_CONVERGE_FROM_REF / 100:.1f}, all thresholds: AUC "
                f"{c['AUC_script4'].min():.3f}–{c['AUC_script4'].max():.3f}")
            c2 = tm[tm["refinement_pct"] < CSD_CONVERGE_FROM_REF]
            say(f"   Refinement <  {CSD_CONVERGE_FROM_REF / 100:.1f}, all thresholds: AUC "
                f"{c2['AUC_script4'].min():.3f}–{c2['AUC_script4'].max():.3f}")
        if m == "dti":
            for pv_, g in tm.groupby("param_value"):
                p = g[g["refinement_pct"] >= DTI_PLATEAU_FROM_REF]
                say(f"   {PARAM_LABEL[m]} {pv_:.2f}, refinement >= {DTI_PLATEAU_FROM_REF / 100:.1f}: "
                    f"AUC {p['AUC_script4'].min():.4f}–{p['AUC_script4'].max():.4f} "
                    f"(spread {p['AUC_script4'].max() - p['AUC_script4'].min():.4f})")
    return best


# --------------------------------------------------------------------------
# D. Distances
# --------------------------------------------------------------------------

def section_d(df, t, best, out_dir) -> None:
    header("D. Distance of DES points to the tract (distance_mm = nearest streamline segment)")
    rows = []
    for (m, pv, ref), g in df.groupby(["method", "param_value", "refinement_pct"]):
        row = {"method": m, "param_value": pv, "refinement_pct": ref}
        for val, name in (("p", "pos"), ("n", "neg")):
            x = g.loc[g["valence"] == val, "distance_mm"]
            row.update({f"n_{name}": len(x), f"mean_{name}": x.mean(), f"sd_{name}": x.std(ddof=1),
                        f"median_{name}": x.median(), f"q1_{name}": x.quantile(.25),
                        f"q3_{name}": x.quantile(.75), f"n_zero_{name}": int((x == 0).sum())})
        row["mean_diff_neg_minus_pos"] = row["mean_neg"] - row["mean_pos"]
        rows.append(row)
    dist = pd.DataFrame(rows).sort_values(["method", "param_value", "refinement_pct"])
    dist.to_csv(os.path.join(out_dir, "distances_by_setting.csv"), index=False)

    for m in METHODS:
        dm = dist[dist["method"] == m]
        if dm.empty:
            continue
        least = dm.sort_values(["param_value", "refinement_pct"]).iloc[0]
        b = dm[(dm["param_value"] == best[m][0]) & (dm["refinement_pct"] == best[m][1])].iloc[0]
        for lbl, r in (("least restrictive", least), ("best", b)):
            say(f"{fmt_setting(m, r['param_value'], r['refinement_pct'])}  [{lbl}]")
            say(f"   non-MEP-evoking: {r['mean_neg']:.2f} ± {r['sd_neg']:.2f} mm (n={r['n_neg']})   "
                f"MEP-evoking: {r['mean_pos']:.2f} ± {r['sd_pos']:.2f} mm (n={r['n_pos']})")
            say(f"   difference (neg − pos): {r['mean_diff_neg_minus_pos']:.2f} mm "
                f"(from rounded means: {round(r['mean_neg'], 1) - round(r['mean_pos'], 1):.1f} mm)")
    say("All settings: see distances_by_setting.csv")


# --------------------------------------------------------------------------
# E. alpha and stimulation radius
# --------------------------------------------------------------------------

def section_e(t, best, out_dir) -> None:
    header("E. Scaling factor alpha (mm/sqrt(mA)) and stimulation radius r = alpha * sqrt(I)")
    a = t[["method", "param_value", "refinement_pct", "alpha_script4"]].rename(columns={"alpha_script4": "alpha"})
    for I in CURRENTS_FOR_RADIUS:
        a[f"radius_mm_at_{I}mA"] = a["alpha"] * np.sqrt(I)
    a.to_csv(os.path.join(out_dir, "alpha_radius.csv"), index=False)

    for m in METHODS:
        am = a[a["method"] == m]
        if am.empty:
            continue
        say(f"\n{m.upper()}: alpha range {am['alpha'].min():.3f}–{am['alpha'].max():.3f}")
        for pv, g in am.groupby("param_value"):
            g = g.sort_values("refinement_pct")
            say(f"   {PARAM_LABEL[m]} {pv:.2f}: {g['alpha'].min():.3f}–{g['alpha'].max():.3f}   "
                f"[{' '.join(f'{x:.2f}' for x in g['alpha'])}]")
        smallest = am.nsmallest(3, "alpha")
        say("   Three smallest alphas: " + "; ".join(
            f"{r.param_value:.2f}/{r.refinement_pct / 100:.1f} = {r.alpha:.3f}" for r in smallest.itertuples()))
        b = am[(am["param_value"] == best[m][0]) & (am["refinement_pct"] == best[m][1])].iloc[0]
        say(f"   Best setting {fmt_setting(m, *best[m])}: alpha {b['alpha']:.4f} -> radius "
            + ", ".join(f"{b[f'radius_mm_at_{I}mA']:.2f} mm at {I} mA" for I in CURRENTS_FOR_RADIUS))
        say(f"      (from alpha rounded to 2 decimals: "
            + ", ".join(f"{round(b['alpha'], 2) * np.sqrt(I):.2f} mm at {I} mA" for I in CURRENTS_FOR_RADIUS) + ")")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def ask_path(prompt: str, default: str | None = None) -> str:
    suffix = f" (Enter for {default})" if default else ""
    p = input(f"{prompt}{suffix}: ").strip().strip("'\"")
    return p or default


def main():
    in3 = ask_path("Enter the output folder of roc_analysis.py")
    in4 = ask_path("Enter the output folder of roc_analysis_validation.py",
                   os.path.join(in3, "validation"))
    out = ask_path("Enter the output folder for this script", os.path.join(in3, "descriptives"))
    for f in (os.path.join(in3, "distances_long.csv"), os.path.join(in3, "roc_summary.csv"),
              os.path.join(in4, "auc_jackknife.csv")):
        if not os.path.isfile(f):
            print(f"Missing {f} -- run scripts 3 and 4 first.")
            return
    os.makedirs(out, exist_ok=True)

    df = pd.read_csv(os.path.join(in3, "distances_long.csv"), float_precision="round_trip")
    roc3 = pd.read_csv(os.path.join(in3, "roc_summary.csv"), float_precision="round_trip")
    jk = pd.read_csv(os.path.join(in4, "auc_jackknife.csv"), float_precision="round_trip")

    section_a(df, out)
    t = section_b(df, roc3, jk, out)
    best = section_c(t)
    section_d(df, t, best, out)
    section_e(t, best, out)

    with open(os.path.join(out, "text_numbers.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_lines) + "\n")
    print(f"\n Wrote des_points.csv, table1.csv, distances_by_setting.csv, alpha_radius.csv, "
          f"text_numbers.txt to {out}")


if __name__ == "__main__":
    main()
