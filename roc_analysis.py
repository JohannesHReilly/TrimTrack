#!/usr/bin/env python3
"""
roc_analysis.py
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import pydicom
from pydicom.tag import Tag
import matplotlib
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brainlab_mesh import (
    find_all_dicom_files,
    find_first_dicom_file_recursive,
    is_surface_mesh_dicom,
    extract_segment_description,
    parse_tract_params,
    load_tract_file,
)

# numpy >=2.0 renamed trapz -> trapezoid; fall back for older numpy
_trapz = getattr(np, "trapezoid", None) or np.trapz

COORD_FILENAME = "stim_coords_T.txt"
VALS_FILENAME = "stim_vals.txt"

# A tract DICOM and the T1 it was tracked on must share this tag (DICOM PS3.3 C.7.4.1)
FRAME_OF_REFERENCE_UID = Tag(0x0020, 0x0052)

T1_FOLDER_NAME_RE = re.compile(r"_t1$", re.IGNORECASE)


# --------------------------------------------------------------------------
# Loading per-patient inputs
# --------------------------------------------------------------------------

def _split_row(line: str) -> list[str]:
    parts = line.rstrip("\n").split("\t")
    if len(parts) == 1:
        parts = line.split()
    return [p.strip() for p in parts]


def load_stim_coords(path: str) -> np.ndarray:
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            parts = _split_row(line)
            if len(parts) < 3:
                continue
            try:
                xyz = [float(p.replace(",", ".")) for p in parts[:3]]
            except ValueError:
                continue  # header row
            rows.append(xyz)
    if not rows:
        raise ValueError(f"No numeric x\\ty\\tz rows found in {path}")
    return np.array(rows, dtype=np.float64)


def load_stim_vals(path: str) -> pd.DataFrame:
    """stim_vals.txt: strength \t valence(p/n) \t muscle (muscle ignored)."""
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            parts = _split_row(line)
            if len(parts) < 2:
                continue
            try:
                strength = float(parts[0].replace(",", "."))
            except ValueError:
                continue  # header row
            valence_raw = parts[1].strip().lower()
            if valence_raw in ("p", "pos", "positive", "1", "true"):
                valence = "p"
            elif valence_raw in ("n", "neg", "negative", "0", "false"):
                valence = "n"
            else:
                print(f"⚠️ {path}: unrecognised valence '{parts[1]}', skipping row")
                continue
            muscle = parts[2] if len(parts) > 2 else None
            rows.append({"strength": strength, "valence": valence, "muscle": muscle})
    if not rows:
        raise ValueError(f"No valid rows found in {path}")
    return pd.DataFrame(rows)


def _frame_of_reference_uid(ds: pydicom.Dataset) -> str | None:
    elem = ds.get(FRAME_OF_REFERENCE_UID, None)
    return str(elem.value) if elem is not None else None


def _build_tract_label(folder_name: str, file_name: str, parsed: dict) -> str:
    param_code = f"{round(parsed['param_value'] * 100):03d}"
    ref_code = f"{round(parsed['refinement_pct']):03d}"
    tag = f"{parsed['method']}_{parsed['param_prefix']}{param_code}_ref{ref_code}"
    return f"{folder_name}/{file_name}::{tag}"


def find_patient_tract_files(patient_dir: str) -> list[tuple[str, str, str | None, dict]]:
    """Returns (tract_label, dicom_file_path, frame_of_reference_uid, parsed)
    for every tract DICOM file found anywhere under patient_dir."""
    found = []
    for current_dir, _subdirs, _files in os.walk(patient_dir):
        for dicom_path in find_all_dicom_files(current_dir):
            try:
                ds = pydicom.dcmread(dicom_path, stop_before_pixels=True)
            except Exception:
                continue
            if not is_surface_mesh_dicom(ds):
                continue

            descriptions = extract_segment_description(ds)
            if not descriptions:
                print(f"{dicom_path}: no Segment Description found, skipping")
                continue
            parsed = parse_tract_params(descriptions[0])
            if parsed is None:
                print(f"{dicom_path}: has a Segment Description but method/FA-or-amplitude/"
                      f"refinement couldn't be parsed from it, skipping")
                continue

            folder_name = os.path.basename(current_dir.rstrip(os.sep))
            file_name = os.path.basename(dicom_path)
            label = _build_tract_label(folder_name, file_name, parsed)
            found.append((label, dicom_path, _frame_of_reference_uid(ds), parsed))
    return found


def find_patient_t1_frame_of_reference(patient_dir: str) -> tuple[str | None, str | None]:
    """Looks for a folder anywhere under patient_dir whose name ends in
    '_t1' and holds a DICOM file. Returns (frame_of_reference_uid, dicom_path_used), or (None, None)
    if no such folder is found."""
    for current_dir, _subdirs, _files in os.walk(patient_dir):
        name = os.path.basename(current_dir.rstrip(os.sep))
        if not T1_FOLDER_NAME_RE.search(name):
            continue
        dicom_path = find_first_dicom_file_recursive(current_dir)
        if not dicom_path:
            continue
        try:
            ds = pydicom.dcmread(dicom_path, stop_before_pixels=True)
        except Exception:
            continue
        frame_uid = _frame_of_reference_uid(ds)
        if frame_uid is not None:
            return frame_uid, dicom_path
    return None, None


# --------------------------------------------------------------------------
# Step 1: distances
# --------------------------------------------------------------------------

def nearest_distances(coords: np.ndarray, tract_points: np.ndarray) -> np.ndarray:
    """Distance from each stimulation point to the nearest tract POINT
    (streamline vertex or mesh vertex)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(tract_points)
    dist, _idx = tree.query(coords, k=1)
    return dist


def nearest_segment_distances(coords: np.ndarray, streamlines: list[np.ndarray],
                              chunk: int = 200_000) -> np.ndarray:
    """Distance from each stimulation point to the nearest streamline SEGMENT."""
    starts = np.vstack([sl[:-1] for sl in streamlines if len(sl) >= 2])
    ends = np.vstack([sl[1:] for sl in streamlines if len(sl) >= 2])
    seg = ends - starts
    seg_len2 = np.einsum("ij,ij->i", seg, seg)
    seg_len2[seg_len2 == 0] = 1e-12          
    out = np.empty(len(coords))
    for i, c in enumerate(coords):
        best = np.inf
        for k in range(0, len(starts), chunk):
            a, v, l2 = starts[k:k + chunk], seg[k:k + chunk], seg_len2[k:k + chunk]
            t = np.clip(np.einsum("ij,ij->i", c - a, v) / l2, 0.0, 1.0)
            proj = a + t[:, None] * v
            best = min(best, np.sqrt(np.min(np.einsum("ij,ij->i", c - proj, c - proj))))
        out[i] = best
    return out


def build_distance_table(patients_root: str, to_ras: bool,
                         output_dir: str | None = None) -> pd.DataFrame:
    rows = []

    skip = os.path.realpath(output_dir) if output_dir else None
    patients = sorted(
        d for d in os.listdir(patients_root)
        if os.path.isdir(os.path.join(patients_root, d))
        and os.path.realpath(os.path.join(patients_root, d)) != skip
    )

    for patient in patients:
        patient_dir = os.path.join(patients_root, patient)
        coord_path = os.path.join(patient_dir, COORD_FILENAME)
        vals_path = os.path.join(patient_dir, VALS_FILENAME)

        if not os.path.isfile(coord_path) or not os.path.isfile(vals_path):
            print(f"{patient}: missing {COORD_FILENAME} or {VALS_FILENAME}, skipping")
            continue

        coords = load_stim_coords(coord_path)
        vals = load_stim_vals(vals_path)

        if len(coords) != len(vals):
            print(f"{patient}: {COORD_FILENAME} has {len(coords)} rows but "
                  f"{VALS_FILENAME} has {len(vals)} rows -- skipping patient")
            continue

        tract_files = find_patient_tract_files(patient_dir)
        if not tract_files:
            print(f"{patient}: no tract DICOM files found, skipping")
            continue

        t1_frame_uid, t1_dicom_path = find_patient_t1_frame_of_reference(patient_dir)
        if t1_frame_uid is None:
            print(f"{patient}: no '*_t1' folder with a readable DICOM found -- "
                  f"can't verify tracts share the T1's Frame of Reference")
        else:
            print(f"   T1 Frame of Reference ({os.path.basename(os.path.dirname(t1_dicom_path))}): {t1_frame_uid}")

        n_mismatch = 0
        for tract_label, dicom_path, tract_frame_uid, parsed in tract_files:
            if t1_frame_uid is None or tract_frame_uid is None:
                frame_match = None  
            else:
                frame_match = (tract_frame_uid == t1_frame_uid)
                if not frame_match:
                    n_mismatch += 1
                    print(f"FRAME OF REFERENCE MISMATCH: {patient}/{tract_label}\n"
                          f"     tract FoR: {tract_frame_uid}\n"
                          f"     T1 FoR:    {t1_frame_uid}\n"
                          f"   This tract was NOT created on the same T1 as the one in this patient's folder.")

            try:
                surfaces = load_tract_file(dicom_path, to_ras=to_ras)
            except Exception as e:
                print(f"{patient}/{tract_label}: failed to parse {dicom_path}: {e}")
                continue
            pooled = np.vstack([s.all_points() for s in surfaces if len(s.all_points())])
            if pooled.size == 0:
                print(f"{patient}/{tract_label}: tract has no points, skipping")
                continue

            dist_point = nearest_distances(coords, pooled)
            streamlines = [sl for s in surfaces for sl in s.streamlines if len(sl) >= 2]
            has_mesh = any(not s.streamlines and s.triangles is not None and len(s.triangles)
                           for s in surfaces)
            if has_mesh or not streamlines:
                raise SystemExit(
                    f"{patient}/{tract_label}: tract is stored as a surface mesh"
                    + (" (alongside streamlines)" if streamlines else "")
                    + " -- this pipeline only measures distances to streamline segments. "
                      "Stopping; no outputs written.")
            dist = nearest_segment_distances(coords, streamlines)
            for i in range(len(coords)):
                rows.append({
                    "patient": patient,
                    "tract": tract_label,
                    "method": parsed["method"],
                    "param_value": parsed["param_value"],
                    "refinement_pct": parsed["refinement_pct"],
                    "stim_index": i,
                    "distance_mm": dist[i],               # to nearest streamline segment
                    "distance_point_mm": dist_point[i],   # to nearest stored point (for comparison)
                    "strength": vals.loc[i, "strength"],
                    "valence": vals.loc[i, "valence"],
                    "muscle": vals.loc[i, "muscle"],
                    "t1_frame_uid": t1_frame_uid,
                    "tract_frame_uid": tract_frame_uid,
                    "frame_of_reference_match": frame_match,
                })

        status = f"{n_mismatch} FRAME MISMATCH(ES)" if n_mismatch else "frame OK"
        print(f"{patient}: {len(tract_files)} tract file(s) processed, "
              f"{len(coords)} stim point(s), {status}")

    df = pd.DataFrame(rows)

    if not df.empty:
        combos = df[["method", "param_value", "refinement_pct"]].drop_duplicates().sort_values(
            ["method", "param_value", "refinement_pct"])
        print("\nDistinct (method, FA-or-amplitude, refinement%) combinations found "
              "-- each becomes its own ROC curve:")
        for _, row in combos.iterrows():
            print(f"   {row['method']}  param={row['param_value']:.2f}  ref={int(row['refinement_pct'])}%")

        all_patients = sorted(df["patient"].unique())
        print(f"\nMethod coverage ({len(all_patients)} patients with usable data):")
        for method in ("dti", "csd"):
            have = sorted(df.loc[df["method"] == method, "patient"].unique())
            missing = [p for p in all_patients if p not in have]
            print(f"   {method.upper()}: {len(have)}/{len(all_patients)} patients"
                  + (f"  (missing: {', '.join(missing)})" if missing else "  (all patients)"))

    return df


# --------------------------------------------------------------------------
# Step 2: ROC per (method, refinement, model)
# --------------------------------------------------------------------------

def compute_roc(df_group: pd.DataFrame, model: str) -> tuple[pd.DataFrame, float]:
    """df_group: rows for one (method, refinement), pooled across patients,
    one row per stimulation point (reduced to that tract)."""
    d = df_group.copy()
    if model == "linear":
        d["alpha_row"] = d["distance_mm"] / d["strength"]
    elif model == "sqrt":
        d["alpha_row"] = d["distance_mm"] / np.sqrt(d["strength"])
    else:
        raise ValueError(f"Unknown model: {model}")

    d["label"] = d["valence"] == "p"
    d = d.sort_values("alpha_row", kind="mergesort")

    P = d["label"].sum()
    N = len(d) - P
    if P == 0 or N == 0:
        return pd.DataFrame(), float("nan")

    s = d["alpha_row"].to_numpy()
    lab = d["label"].to_numpy()
    tp = np.cumsum(lab)
    fp = np.cumsum(~lab)
    # tied alpha_row vals are one threshold: keep only the last row of each tied group
    last = np.r_[s[1:] != s[:-1], True]

    roc_curve = pd.DataFrame({
        "alpha": np.r_[-np.inf, s[last]],
        "TPR": np.r_[0.0, tp[last] /P],
        "FPR": np.r_[0.0, fp[last] / N]
        })

    auc_val = _trapz(roc_curve["TPR"], roc_curve["FPR"])
    return roc_curve, auc_val


def best_alpha_point(roc_curve: pd.DataFrame) -> pd.Series:
    dist = (roc_curve["TPR"] - roc_curve["FPR"]) / np.sqrt(2)
    return roc_curve.loc[dist.idxmax()]


def evaluate_at_alpha(df_group: pd.DataFrame, model: str, alpha: float) -> dict:
    d = df_group.copy()
    if model == "linear":
        alpha_row = d["distance_mm"] / d["strength"]
    else:
        alpha_row = d["distance_mm"] / np.sqrt(d["strength"])
    pred_pos = alpha_row <= alpha

    tp = (pred_pos & (d["valence"] == "p")).sum()
    fp = (pred_pos & (d["valence"] == "n")).sum()
    fn = (~pred_pos & (d["valence"] == "p")).sum()
    tn = (~pred_pos & (d["valence"] == "n")).sum()

    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan

    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "sensitivity": sens, "specificity": spec, "PPV": ppv, "NPV": npv}


def run_roc_analysis(df: pd.DataFrame, models=("linear", "sqrt")):

    curves = {}
    summary_rows = []

    for (method, param_value, refinement_pct), grp in df.groupby(["method", "param_value", "refinement_pct"]):
        for model in models:
            roc_curve, auc_val = compute_roc(grp, model)
            if roc_curve.empty:
                print(f"⚠️ {method} param={param_value:.2f} ref{refinement_pct}% ({model}): "
                      f"all-positive or all-negative, no ROC curve")
                continue
            curves[(method, param_value, refinement_pct, model)] = roc_curve

            best = best_alpha_point(roc_curve)
            best_alpha = best["alpha"]
            metrics = evaluate_at_alpha(grp, model, best_alpha)

            summary_rows.append({
                "method": method,
                "param_value": param_value,
                "refinement_pct": refinement_pct,
                "model": model,
                "n_patients": grp["patient"].nunique(),
                "n_stim_points": len(grp),
                "n_positive": int((grp["valence"] == "p").sum()),
                "n_negative": int((grp["valence"] == "n").sum()),
                "AUC": auc_val,
                "best_alpha": best_alpha,
                **metrics,
            })

    summary = pd.DataFrame(summary_rows)
    return curves, summary


# --------------------------------------------------------------------------
# Step 3: plotting
# --------------------------------------------------------------------------

def plot_roc_panels(curves: dict, model: str, save_path: str):
    methods = ["dti", "csd"]
    param_label = {"dti": "FA threshold", "csd": "amplitude threshold"}
    cmaps = {"dti": matplotlib.colormaps["Blues"], "csd": matplotlib.colormaps["Reds"]}
    alpha_unit = "mm/mA" if model == "linear" else "mm/\u221amA"

    params_by_method = {
        method: sorted({pv for (m, pv, _ref, mdl) in curves.keys() if m == method and mdl == model})
        for method in methods
    }

    n_cols = max(max((len(v) for v in params_by_method.values()), default=0), 1)
    n_rows = len(methods)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5 * n_cols, 6 * n_rows),
                             sharex=True, sharey=True, squeeze=False)

    for row, method in enumerate(methods):
        params = params_by_method[method]
        all_refs = sorted({ref for (m, _pv, ref, mdl) in curves.keys() if m == method and mdl == model})
        cmap = cmaps[method]

        def colour_for(ref, all_refs=all_refs, cmap=cmap):
            if len(all_refs) <= 1:
                return cmap(0.7)
            frac = all_refs.index(ref) / (len(all_refs) - 1)
            return cmap(0.3 + 0.7 * frac)

        for col in range(n_cols):
            ax = axes[row][col]
            ax.plot([0, 1], [0, 1], "--", color="lightgrey", zorder=0)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.set_aspect("equal")
            ax.grid(True, linestyle="--", alpha=0.3)

            if col >= len(params):
                ax.axis("off")
                continue

            pv = params[col]
            refs = sorted({r for (m, p, r, mdl) in curves.keys()
                           if m == method and p == pv and mdl == model})
            for ref in refs:
                roc_curve = curves[(method, pv, ref, model)]
                auc_val = _trapz(roc_curve["TPR"], roc_curve["FPR"])
                best = best_alpha_point(roc_curve)
                colour = colour_for(ref)
                ax.plot(roc_curve["FPR"], roc_curve["TPR"], color=colour, linewidth=1.6,
                        label=f"{ref:>3g}%   AUC {auc_val:.2f}   \u03b1 {best['alpha']:.2f}")
                ax.plot(best["FPR"], best["TPR"], marker="o", markersize=5, color=colour,
                        markeredgecolor="black", markeredgewidth=0.6, zorder=5)

            ax.set_title(f"{method.upper()}, {param_label[method]} {pv:.2f}", fontsize=13)
            ax.legend(fontsize=8, loc="lower right", framealpha=0.9,
                      title=f"Refinement   AUC   best \u03b1 ({alpha_unit})", title_fontsize=8,
                      prop={"family": "monospace", "size": 8})

        axes[row][0].set_ylabel("True positive rate (sensitivity)")

    for col in range(n_cols):
        axes[-1][col].set_xlabel("False positive rate (1 \u2013 specificity)")

    fig.suptitle(f"ROC curves by refinement % \u2014 {model} current-spread model "
                 f"(\u25cf = best \u03b1)", fontsize=15)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\u2705 Saved {save_path}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patients_root", nargs="?", help="Folder containing one subfolder per patient")
    ap.add_argument("output_dir", nargs="?", help="Where to write the distance table, summary CSV, and ROC plots")
    ap.add_argument("--coords-are-lps", action="store_true",
                     help="Skip LPS->RAS conversion of tract points (use only if stim_coords_T.txt "
                          "is DICOM-native LPS rather than mrview/RAS)")
    ap.add_argument("--allow-frame-mismatch", action="store_true",
                    help="Continue even if a tract's Frame of Reference differs from, or could not be "
                         "checked against, the patient's T1 (default: stop)")
    args = ap.parse_args()

    if not args.patients_root:
        args.patients_root = input("Enter the full path to the top-level patients folder: ").strip()
    if not args.output_dir:
        args.output_dir = input("Enter the full path to the output folder (will be created): ").strip()

    return args


def main():
    args = parse_args()

    if not os.path.isdir(args.patients_root):
        print(f"Invalid directory path: {args.patients_root}")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    to_ras = not args.coords_are_lps

    print("Step 1: computing distances")
    df = build_distance_table(args.patients_root, to_ras=to_ras, output_dir=args.output_dir)
    if df.empty:
        print("No data produced -- check patient folder layout and filenames.")
        return

    # Frame of Reference check: stop unless every tract shares the T1's frame
    ok = df["frame_of_reference_match"].astype(str) == "True"
    if not ok.all():
        bad = (df.loc[~ok, ["patient", "tract", "frame_of_reference_match"]]
               .drop_duplicates().sort_values(["patient", "tract"]))
        bad_path = os.path.join(args.output_dir, "frame_check_failed.csv")
        bad.to_csv(bad_path, index=False)
        n_false = int((bad["frame_of_reference_match"].astype(str) == "False").sum())
        print(f"\n Frame of Reference check failed for {len(bad)} tract file(s) "
              f"({n_false} mismatched, {len(bad) - n_false} could not be checked) -- see {bad_path}")
        if not args.allow_frame_mismatch:
            print("   Stopping: distances_long.csv and the ROC analysis are NOT written. Resolve these "
                  "tracts, or rerun with --allow-frame-mismatch to keep them anyway.")
            return
        print("   --allow-frame-mismatch given: continuing with these tracts included.")

    dist_path = os.path.join(args.output_dir, "distances_long.csv")
    df.to_csv(dist_path, index=False)
    print(f"Wrote {dist_path} ({len(df)} rows)")

    print("\n Step 2: ROC analysis")
    curves, summary = run_roc_analysis(df, models=("linear", "sqrt"))
    summary_path = os.path.join(args.output_dir, "roc_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"Wrote {summary_path}")

    print("\n Step 3: plotting")
    for model in ("linear", "sqrt"):
        save_path = os.path.join(args.output_dir, f"roc_{model}.svg")
        plot_roc_panels(curves, model, save_path)


if __name__ == "__main__":
    main()
