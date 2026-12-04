#!/usr/bin/env python3
"""
4_roc_analysis_validation.py

Leave-one-patient-out 
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

DIST_FILENAME = "distances_long.csv"
MODELS = ("linear", "sqrt")
METHODS = ("dti", "csd")
PARAM_LABEL = {"dti": "FA threshold", "csd": "amplitude threshold"}
CMAPS = {"dti": "Blues", "csd": "Reds"}
# Settings whose AUC is within AUC_TIE_TOL of the best AUC count as equally
# good. Among them the LEAST restrictive one is chosen: lowest FA/amplitude
# threshold first, then lowest refinement %. (Set AUC_TIE_TOL = 0 to only
# treat numerically identical AUCs as ties.)
AUC_TIE_TOL = 0.005

_trapz = getattr(np, "trapezoid", None) or np.trapz


# --------------------------------------------------------------------------
# ROC helpers (tie-aware)
# --------------------------------------------------------------------------

def alpha_rows(d: pd.DataFrame, model: str) -> np.ndarray:
    if model == "linear":
        return (d["distance_mm"] / d["strength"]).to_numpy()
    if model == "sqrt":
        return (d["distance_mm"] / np.sqrt(d["strength"])).to_numpy()
    raise ValueError(model)


def roc_from_scores(scores, labels) -> pd.DataFrame:
    """ROC for 'positive if score <= threshold'; tied scores form one threshold."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, bool)

    P = labels.sum()
    N = (~labels).sum()
    if P == 0 or N == 0:
        return pd.DataFrame(columns=["alpha", "TPR", "FPR"])

    order = np.argsort(scores, kind="mergesort")
    s, lab = scores[order], labels[order]
    tp = np.cumsum(lab)
    fp = np.cumsum(~lab)
    last = np.r_[s[1:] != s[:-1], True]  # last index of each tied-score group
    return pd.DataFrame({
        "alpha": np.r_[-np.inf, s[last]],
        "TPR": np.r_[0.0, tp[last] / P],
        "FPR": np.r_[0.0, fp[last] / N],
    })


def auc_of(roc: pd.DataFrame) -> float:
    return float(_trapz(roc["TPR"], roc["FPR"])) if len(roc) else np.nan


def youden_alpha(roc: pd.DataFrame) -> float:
    j = roc["TPR"] - roc["FPR"]
    return float(roc.loc[j.idxmax(), "alpha"])


def setting_auc(d: pd.DataFrame, model: str) -> tuple[float, float]:
    """(AUC, Youden alpha) for one setting's rows."""
    roc = roc_from_scores(alpha_rows(d, model), d["valence"].eq("p"))
    if roc.empty:
        return np.nan, np.nan
    return auc_of(roc), youden_alpha(roc)


def pick_best(aucs: dict) -> tuple[tuple, int]:
    valid = {k: a for k, a in aucs.items() if not np.isnan(a)}
    best = max(valid.values())
    tied = sorted(k for k, a in valid.items() if a >= best - AUC_TIE_TOL)
    return tied[0], len(tied)


def confusion(pred, labels) -> dict:
    """TP/FP/FN/TN from binary calls (pred = alpha_row <= alpha) and labels."""
    pred = np.asarray(pred, bool)
    lab = np.asarray(labels, bool)
    return {"TP": int((pred & lab).sum()), "FP": int((pred & ~lab).sum()),
            "FN": int((~pred & lab).sum()), "TN": int((~pred & ~lab).sum())}


def rates(c: dict) -> dict:
    def ratio(a, b):
        return a / (a + b) if (a + b) else np.nan
    return {"sensitivity": ratio(c["TP"], c["FN"]), "specificity": ratio(c["TN"], c["FP"]),
            "PPV": ratio(c["TP"], c["FP"]), "NPV": ratio(c["TN"], c["FN"])}


# --------------------------------------------------------------------------
# LOPO + jackknife
# --------------------------------------------------------------------------

def run_validation(df: pd.DataFrame):
    fold_rows, oof_rows, jack_rows, full_rows = [], [], [], []
    n_by_method = {}

    for method in METHODS:
        dm = df[df["method"] == method]
        if dm.empty:
            continue
        patients = sorted(dm["patient"].unique())   # only patients with this method
        n_by_method[method] = len(patients)
        settings = sorted(dm.groupby(["param_value", "refinement_pct"]).groups.keys())
        by_setting = {s: g for s, g in dm.groupby(["param_value", "refinement_pct"])}

        for model in MODELS:
            # full-data (apparent) AUC per setting
            for (pv, ref) in settings:
                auc, alpha = setting_auc(by_setting[(pv, ref)], model)
                full_rows.append({"method": method, "model": model, "param_value": pv,
                                  "refinement_pct": ref, "AUC_full": auc, "alpha_full": alpha})

            for held in patients:
                # 1) training AUC of every setting
                train = {}
                for s in settings:
                    g = by_setting[s]
                    if not (g["patient"] == held).any():
                        continue  # withheld patient lacks this setting: can't be applied to them
                    auc, alpha = setting_auc(g[g["patient"] != held], model)
                    train[s] = (auc, alpha)
                    # jackknife only over patients with this setting
                    jack_rows.append({"method": method, "model": model, "param_value": s[0],
                                      "refinement_pct": s[1], "held_out": held, "AUC_train": auc})

                aucs = np.array([v[0] for v in train.values()], dtype=float)
                if aucs.size == 0 or np.all(np.isnan(aucs)):
                    continue
                s_best, n_tied = pick_best({s: v[0] for s, v in train.items()})

                # 2) apply the chosen setting + training alpha to the withheld patient
                g = by_setting[s_best]
                test = g[g["patient"] == held]
                auc_train, alpha = train[s_best]
                sc = alpha_rows(test, model)
                lab = test["valence"].eq("p").to_numpy()
                pred = sc <= alpha
                fold_rows.append({"method": method, "model": model, "held_out": held,
                                  "param_value": s_best[0], "refinement_pct": s_best[1],
                                  "n_tied": n_tied, "AUC_train": auc_train, "alpha_train": alpha,
                                  "n_points": len(test), "n_pos": int(lab.sum()),
                                  **confusion(pred, lab)})
                for score, l, pr in zip(sc, lab, pred):
                    oof_rows.append({"method": method, "model": model, "held_out": held,
                                     "score": score, "label": l, "pred": pr})

    folds = pd.DataFrame(fold_rows)
    oof = pd.DataFrame(oof_rows)
    full = pd.DataFrame(full_rows)
    jack = pd.DataFrame(jack_rows)

    # --- jackknife SE / CI per setting 
    keys = ["method", "model", "param_value", "refinement_pct"]
    js = (jack.groupby(keys)["AUC_train"]
          .agg(jk_mean="mean", jk_var=lambda x: np.nanvar(x, ddof=0),
               n_folds="count", n_expected="size")
          .reset_index())
    js["SE"] = np.sqrt((js["n_folds"] - 1) * js["jk_var"])  # (n-1)/n * sum(dev^2)
    # the delete-one jackknife needs every replicate: no CI if any training AUC is undefined
    incomplete = js["n_folds"] < js["n_expected"]
    if incomplete.any():
        print(f"⚠️ {int(incomplete.sum())} setting(s) with undefined jackknife AUCs "
              "(a training set with only positives or only negatives) -- no CI reported:")
        print(js.loc[incomplete, keys + ["n_folds", "n_expected"]].to_string(index=False))
        js.loc[incomplete, "SE"] = np.nan
    jk = full.merge(js[keys + ["SE", "n_folds", "n_expected"]], on=keys, how="left")
    jk["CI_low"] = (jk["AUC_full"] - 1.96 * jk["SE"]).clip(0, 1)
    jk["CI_high"] = (jk["AUC_full"] + 1.96 * jk["SE"]).clip(0, 1)

    # --- selection frequency 
    sel = folds.assign(weight=1.0)
    sel = sel.groupby(keys)["weight"].sum().rename("n_folds_selected").reset_index()
    sel["n_patients_with_method"] = sel["method"].map(n_by_method)
    sel["fraction_of_folds"] = sel["n_folds_selected"] / sel["n_patients_with_method"]

    # --- summary per method x model 
    summary_rows, oof_curves = [], {}
    for (method, model), g in oof.groupby(["method", "model"]):
        roc = roc_from_scores(g["score"], g["label"])
        oof_curves[(method, model)] = roc
        c = confusion(g["pred"], g["label"])
        app = full[(full["method"] == method) & (full["model"] == model)]
        (bpv, bref), _ = pick_best({(r.param_value, r.refinement_pct): r.AUC_full
                                     for r in app.itertuples()})
        best_app = app[(app["param_value"] == bpv) & (app["refinement_pct"] == bref)].iloc[0]
        fm = folds[(folds["method"] == method) & (folds["model"] == model)]
        summary_rows.append({
            "method": method, "model": model,
            "n_patients_with_method": n_by_method[method], "n_folds": g["held_out"].nunique(),
            "apparent_best_setting": f"{best_app['param_value']:.2f} / {best_app['refinement_pct']:g}%",
            "AUC_apparent_best": best_app["AUC_full"],
            "AUC_out_of_fold": auc_of(roc),
            "optimism": best_app["AUC_full"] - auc_of(roc),
            "folds_with_ties": int((fm.groupby("held_out")["n_tied"].first() > 1).sum()),
            **{k: round(v, 2) for k, v in c.items()}, **rates(c),
        })
    summary = pd.DataFrame(summary_rows)

    return folds, summary, sel, jk, full, oof_curves, n_by_method


def report_coverage(df: pd.DataFrame) -> None:
    all_patients = sorted(df["patient"].unique())
    print(f"\n Method coverage ({len(all_patients)} patients in total)")
    for method in METHODS:
        dm = df[df["method"] == method]
        have = sorted(dm["patient"].unique())
        missing = [p for p in all_patients if p not in have]
        line = f"   {method.upper()}: {len(have)}/{len(all_patients)} patients"
        line += f"  (missing: {', '.join(missing)})" if missing else "  (all patients)"
        print(line)
        if dm.empty:
            continue
        per_setting = dm.groupby(["param_value", "refinement_pct"])["patient"].nunique()
        partial = per_setting[per_setting < len(have)]
        for (pv, ref), n_p in partial.items():
            print(f"      \u26a0\ufe0f {PARAM_LABEL[method]} {pv:.2f} / {ref:g}%: only {n_p}/{len(have)} patients")
    print("   Folds and selection percentages use the patients who have each method.\n")


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

def plot_plateau(jk: pd.DataFrame, model: str, path: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, method in zip(axes, METHODS):
        d = jk[(jk["method"] == method) & (jk["model"] == model)]
        pvs = sorted(d["param_value"].unique())
        cmap = matplotlib.colormaps[CMAPS[method]]
        for i, pv in enumerate(pvs):
            g = d[d["param_value"] == pv].sort_values("refinement_pct")
            col = cmap(0.45 + 0.5 * i / max(len(pvs) - 1, 1))
            ax.fill_between(g["refinement_pct"], g["CI_low"], g["CI_high"], color=col, alpha=0.15, lw=0)
            ax.plot(g["refinement_pct"], g["AUC_full"], color=col, lw=2, marker="o", ms=5,
                    label=f"{PARAM_LABEL[method]} {pv:.2f}")
        ax.axhline(0.5, color="grey", ls="--", lw=1, zorder=0)
        ax.set_title(method.upper(), fontsize=13)
        ax.set_xlabel("Refinement (%)")
        ax.set_xticks(sorted(d["refinement_pct"].unique()))
        ax.grid(True, ls="--", alpha=0.3)
        ax.legend(fontsize=9, loc="lower right", frameon=False)
    axes[0].set_ylabel("AUC (pooled, 95% CI: patient jackknife)")
    axes[0].set_ylim(0.2, 1.0)
    fig.suptitle(f"AUC across refinement steps — {model} current-spread model", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_selection(sel: pd.DataFrame, full: pd.DataFrame, n_by_method: dict, model: str, path: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    for ax, method in zip(axes, METHODS):
        grid = full[(full["method"] == method) & (full["model"] == model)][["param_value", "refinement_pct"]]
        s = sel[(sel["method"] == method) & (sel["model"] == model)]
        m = grid.merge(s, how="left").fillna({"fraction_of_folds": 0})
        pivot = m.pivot(index="param_value", columns="refinement_pct", values="fraction_of_folds")
        im = ax.imshow(pivot.values, cmap=CMAPS[method], vmin=0, vmax=1, aspect="auto", origin="lower")
        ax.set_xticks(range(pivot.shape[1]), [f"{c:g}" for c in pivot.columns])
        ax.set_yticks(range(pivot.shape[0]), [f"{r:.2f}" for r in pivot.index])
        for (i, j), v in np.ndenumerate(pivot.values):
            if v > 0:
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.55 else "black")
        ax.set_xlabel("Refinement (%)")
        ax.set_ylabel(PARAM_LABEL[method])
        ax.set_title(f"{method.upper()} (n = {n_by_method.get(method, 0)} patients with {method.upper()})",
                     fontsize=13)
        fig.colorbar(im, ax=ax, fraction=0.03, label="Share of folds selected")
    fig.suptitle(f"Setting selected in each leave-one-patient-out fold — {model} model", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_oof_roc(df, full, oof_curves, summary, n_by_method, model: str, path: str):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
    for ax, method in zip(axes, METHODS):
        cmap = matplotlib.colormaps[CMAPS[method]]
        ax.plot([0, 1], [0, 1], "--", color="lightgrey", zorder=0)
        app = full[(full["method"] == method) & (full["model"] == model)]
        if app.empty or (method, model) not in oof_curves:
            ax.set_title(f"{method.upper()} (no data)")
            continue
        (bpv, bref), _ = pick_best({(r.param_value, r.refinement_pct): r.AUC_full
                                     for r in app.itertuples()})
        b = app[(app["param_value"] == bpv) & (app["refinement_pct"] == bref)].iloc[0]
        g = df[(df["method"] == method) & (df["param_value"] == b["param_value"])
               & (df["refinement_pct"] == b["refinement_pct"])]
        roc_app = roc_from_scores(alpha_rows(g, model), g["valence"].eq("p"))
        roc_oof = oof_curves[(method, model)]
        ax.plot(roc_app["FPR"], roc_app["TPR"], color=cmap(0.45), lw=1.8, ls=":",
                label=f"Apparent best ({b['param_value']:.2f}/{b['refinement_pct']:g}%)  "
                      f"AUC {auc_of(roc_app):.2f}")
        ax.plot(roc_oof["FPR"], roc_oof["TPR"], color=cmap(0.9), lw=2.2,
                label=f"Leave-one-patient-out  AUC {auc_of(roc_oof):.2f}")
        r = summary[(summary["method"] == method) & (summary["model"] == model)].iloc[0]
        fpr, tpr = 1 - r["specificity"], r["sensitivity"]
        ax.plot(fpr, tpr, "o", ms=8, color=cmap(0.9), mec="black", mew=0.8, zorder=5,
                label=f"Training α applied: sens {tpr:.2f}, spec {r['specificity']:.2f}")
        ax.set_title(f"{method.upper()} (n = {n_by_method.get(method, 0)} patients)", fontsize=13)
        ax.set_xlabel("False positive rate (1 – specificity)")
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
        ax.grid(True, ls="--", alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("True positive rate (sensitivity)")
    fig.suptitle(f"In-sample vs leave-one-patient-out performance — {model} model", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_dir", nargs="?", help="Output folder of roc_analysis.py (holds distances_long.csv)")
    ap.add_argument("output_dir", nargs="?", help="Where to write results (default: <input_dir>/validation)")
    ap.add_argument("--exclude-frame-mismatch", action="store_true",
                    help="Drop tracts flagged frame_of_reference_match == False")
    args = ap.parse_args()
    if not args.input_dir:
        args.input_dir = input("Enter the folder containing distances_long.csv: ").strip().strip('"')
    if not args.output_dir:
        args.output_dir = os.path.join(args.input_dir, "validation")
    return args


def main():
    args = parse_args()
    path = os.path.join(args.input_dir, DIST_FILENAME)
    if not os.path.isfile(path):
        print(f"{path} not found -- run roc_analysis.py first.")
        return
    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(path)
    if "frame_of_reference_match" in df.columns:
        n_bad = (df["frame_of_reference_match"].astype(str) == "False").sum()
        if n_bad:
            print(f"{n_bad} rows come from tracts with a Frame of Reference mismatch"
                  + (" -- excluded." if args.exclude_frame_mismatch else
                     " -- kept (use --exclude-frame-mismatch to drop them)."))
            if args.exclude_frame_mismatch:
                df = df[df["frame_of_reference_match"].astype(str) != "False"]

    print(f"Patients: {df['patient'].nunique()}  |  settings: "
          f"{df.groupby(['method', 'param_value', 'refinement_pct']).ngroups}")
    report_coverage(df)

    folds, summary, sel, jk, full, oof_curves, n_by_method = run_validation(df)

    out = args.output_dir
    folds.to_csv(os.path.join(out, "loo_folds.csv"), index=False)
    summary.to_csv(os.path.join(out, "loo_summary.csv"), index=False)
    sel.to_csv(os.path.join(out, "loo_selection.csv"), index=False)
    jk.to_csv(os.path.join(out, "auc_jackknife.csv"), index=False)
    print(f"Wrote tables to {out}")
    with pd.option_context("display.width", 160, "display.max_columns", 30):
        print(summary.round(3).to_string(index=False))

    for model in MODELS:
        plot_plateau(jk, model, os.path.join(out, f"auc_plateau_{model}.svg"))
        plot_selection(sel, full, n_by_method, model, os.path.join(out, f"loo_selection_{model}.svg"))
        plot_oof_roc(df, full, oof_curves, summary, n_by_method, model,
                     os.path.join(out, f"loo_roc_{model}.svg"))


if __name__ == "__main__":
    main()
