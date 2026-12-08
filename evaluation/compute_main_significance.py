#!/usr/bin/env python3
"""Statistical-significance analysis for the PriorAdapt main family
(CC / BDE / DRG) on the three benchmarks (Pancreas / HNTS / GBM).

Consumes only existing per-case Dice CSVs (dice_hd95_per_case.csv, written by
summarize_holdout_dice_hd95.py). No GPU, no training, no inference. The CSVs
carry one row per foreground label; case-macro Dice = mean over labels, then
mean over cases.

For every (dataset, method) it reports:
  (a) bootstrap 95% CI (10000 resamples, seed 42) of the case-macro mean Dice
      for the clean cell and each of the 5 corruption cells;
  (b) paired Wilcoxon (per-case, same cases, zsplit) of each corruption cell
      vs the SAME method's own clean cell, AND vs the image-only floor's Dice
      on the SAME cases (the safety-floor comparison). One-sided p in both
      directions plus the signed case-macro delta;
  (c) paired Wilcoxon of DRG vs BDE and DRG vs CC on the per-case
      corruption-mean Dice.

Each cell's case-macro mean was cross-checked against the paper's robustness
and main-results tables (match within <=0.001). The run mapping is defined
below and echoed at the top of stdout. Set PRIORADAPT_DATA to the folder that
holds nnUNet_results/ and nnUNet_test_results/ (default <repo>/nnunet_data).
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

DATA = Path(os.environ.get("PRIORADAPT_DATA", Path(__file__).resolve().parents[1] / "nnunet_data"))
RES = DATA / "nnUNet_results"
TEST = DATA / "nnUNet_test_results"

CORRUPTIONS = ["absence", "shift10mm", "dilation8", "erosion8", "dropout75"]
METHODS = ["DRG", "BDE", "CC"]

# ---------------------------------------------------------------------------
# Canonical run mapping. Each entry -> absolute path to dice_hd95_per_case.csv.
# root: TEST = nnUNet_test_results (held-out clean/floor evals);
#       RES  = nnUNet_results (corruption sweep + GBM CC clean).
# Verified: each cell's case-macro mean matches the paper cell within <=0.001.
# ---------------------------------------------------------------------------
def _p(root, dsdir, trainer, plans, tag):
    return root / dsdir / f"{trainer}__{plans}__3d_fullres" / tag / "dice_hd95_per_case.csv"

PLANS = {"Pancreas": "nnUNetPlans", "HNTS": "nnUNetPlans", "GBM": "nnUNetPlansGBM3dSmallB4Dice"}
PRIOR_DS = {
    "Pancreas": "Dataset531_D1PancreasPriorOneHot",
    "HNTS": "Dataset532_D2HNTSPriorOneHot",
    "GBM": "Dataset535_GBMPriorOneHot",
}
FLOOR_DS = {"Pancreas": "Dataset501_D1Pancreas", "HNTS": "Dataset502_D2HNTS", "GBM": "Dataset505_GBM"}
TRAINER = {
    "CC": "nnUNetTrainer_FastAdamW150_BS2x",
    "BDE": "nnUNetTrainerDualEncoder_FastAdamW150_BS2x",
    "DRG": "nnUNetTrainerPriorAdaptV2_FastAdamW150_BS2x",
}
FLOOR_TRAINER = "nnUNetTrainer_FastAdamW150_BS2x"

# clean-cell out_tag per (dataset, method); root flag T=test_results, R=results
CLEAN = {
    ("Pancreas", "CC"):  ("T", "0430_holdout_naive_concat_d1"),
    ("Pancreas", "BDE"): ("T", "0428_holdout_wave_a_d1_dual"),
    ("Pancreas", "DRG"): ("T", "0427_holdout_best_v2_bs2x_d1"),
    ("HNTS", "CC"):  ("T", "0430_holdout_naive_concat_d2"),
    ("HNTS", "BDE"): ("T", "0428_holdout_wave_a_d2_dual"),
    ("HNTS", "DRG"): ("T", "0428_holdout_d2_v2_fast"),
    # GBM CC: the clean cell comes from the clean run of the same corruption
    # sweep (RES) that produced the five GBM CC corruption cells.
    ("GBM", "CC"):  ("R", "0502_eval_clean_naive_d5"),
    ("GBM", "BDE"): ("T", "0428_holdout_wave_a_d5_dual"),
    ("GBM", "DRG"): ("T", "0428_holdout_d5_v2_fast"),
}
# image-only floor clean-cell out_tag per dataset (test_results)
FLOOR_CLEAN = {
    "Pancreas": "0427_d1_plain_fastBS2x_holdout",
    "HNTS": "0428_holdout_d2_nnu_fast",
    "GBM": "0428_holdout_d5_nnu_fast",
}
# corruption out_tag templates per (dataset, method), corr -> tag (all in RES)
def corr_tag(dataset, method, corr):
    if dataset == "GBM":
        if method == "CC":
            # GBM CC corruption cells reported come from the 0502_eval_* sweep
            return f"0502_eval_{corr}_naive_d5"
        if method == "BDE":
            return f"0501_corruption_{corr}_d5_dual"
        return f"0501_corruption_{corr}_d5"          # DRG
    # Pancreas / HNTS
    if method == "CC":
        return f"0430_corruption_{corr}_naive"
    if method == "BDE":
        return f"0429_corruption_{corr}_dual"
    return f"0429_corruption_{corr}"                 # DRG


# ---------------------------------------------------------------------------
# IO helpers (macro-aggregate label rows per case)
# ---------------------------------------------------------------------------
def read_per_case(csv_path: Path) -> dict[str, float] | None:
    """case -> case-macro Dice (mean over the foreground-label rows)."""
    if not csv_path.exists():
        return None
    per_case = defaultdict(list)
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            d = row.get("dice", "")
            if d == "" or d is None:
                continue
            try:
                per_case[row["case"]].append(float(d))
            except ValueError:
                continue
    if not per_case:
        return None
    return {c: float(np.mean(v)) for c, v in per_case.items()}


def bootstrap_ci(values, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = arr[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def paired(a_map, b_map):
    """Return (delta_macro, p_greater, p_less, n) for paired a vs b on shared cases.
    delta = mean(a)-mean(b) over shared cases. p_greater = P(a>b), p_less=P(a<b)."""
    keys = sorted(set(a_map) & set(b_map))
    a = np.array([a_map[k] for k in keys], dtype=float)
    b = np.array([b_map[k] for k in keys], dtype=float)
    n = len(keys)
    delta = float(a.mean() - b.mean())
    if n == 0:
        return delta, float("nan"), float("nan"), 0
    try:
        pg = float(stats.wilcoxon(a, b, alternative="greater", zero_method="zsplit").pvalue)
        pl = float(stats.wilcoxon(a, b, alternative="less", zero_method="zsplit").pvalue)
    except ValueError:
        # all-zero differences -> undefined
        pg = pl = float("nan")
    return delta, pg, pl, n


def csv_path_for(root_flag, dsdir, trainer, plans, tag):
    root = TEST if root_flag == "T" else RES
    return _p(root, dsdir, trainer, plans, tag)


# ---------------------------------------------------------------------------
def main():
    print("=" * 100)
    print("PriorAdapt main-family significance analysis (paired Wilcoxon zsplit + bootstrap 95% CI)")
    print("Bootstrap: 10000 resamples, seed 42. All numbers from existing per-case Dice CSVs.")
    print("=" * 100)

    # Load everything
    data = {}      # (dataset, method, cell) -> case->dice   ; cell in {clean, <corr>}
    floor = {}     # dataset -> case->dice (image-only, clean; corruption-invariant floor)
    mapping_rows = []

    for dataset in ["Pancreas", "HNTS", "GBM"]:
        plans = PLANS[dataset]
        # floor
        fpath = csv_path_for("T", FLOOR_DS[dataset], FLOOR_TRAINER, plans, FLOOR_CLEAN[dataset])
        floor[dataset] = read_per_case(fpath)
        mapping_rows.append((dataset, "image-only floor", "clean", fpath))
        for method in METHODS:
            trainer = TRAINER[method]
            rf, ctag = CLEAN[(dataset, method)]
            cpath = csv_path_for(rf, PRIOR_DS[dataset], trainer, plans, ctag)
            data[(dataset, method, "clean")] = read_per_case(cpath)
            mapping_rows.append((dataset, method, "clean", cpath))
            for corr in CORRUPTIONS:
                tag = corr_tag(dataset, method, corr)
                cp = csv_path_for("R", PRIOR_DS[dataset], trainer, plans, tag)
                data[(dataset, method, corr)] = read_per_case(cp)
                mapping_rows.append((dataset, method, corr, cp))

    # --- mapping table ---
    print("\n" + "#" * 100)
    print("# CANONICAL RUN MAPPING (dataset, method, cell -> per-case CSV, computed case-macro mean, n)")
    print("#" * 100)
    for dataset, method, cell, path in mapping_rows:
        m = read_per_case(path)
        if m is None:
            print(f"  {dataset:9s} {method:16s} {cell:10s}  MISSING  {path}")
        else:
            vals = list(m.values())
            print(f"  {dataset:9s} {method:16s} {cell:10s}  mean={np.mean(vals):.4f} n={len(vals):3d}  "
                  f"{str(path).replace(str(RES.parent)+'/','')}")

    # --- (a) + (b) per dataset/method ---
    for dataset in ["Pancreas", "HNTS", "GBM"]:
        fmap = floor[dataset]
        n_floor = len(fmap) if fmap else 0
        print("\n" + "=" * 100)
        print(f"DATASET: {dataset}   (image-only floor mean={np.mean(list(fmap.values())):.4f}, n={n_floor})")
        if dataset == "GBM":
            print("  NOTE: GBM is small-cohort (n=36 cases / 6 patients); floor-violation tests are underpowered.")
        print("=" * 100)
        for method in METHODS:
            print(f"\n--- {dataset} / {method} ---")
            clean = data[(dataset, method, "clean")]
            cm, clo, chi = bootstrap_ci(list(clean.values()))
            print(f"  clean       : mean={cm:.4f}  95% CI [{clo:.4f}, {chi:.4f}]  n={len(clean)}")
            # clean vs floor
            d, pg, pl, n = paired(clean, fmap)
            print(f"      clean vs floor : delta(method-floor)={d:+.4f}  p(method>floor)={pg:.4g}  "
                  f"p(method<floor)={pl:.4g}  n={n}")
            for corr in CORRUPTIONS:
                cell = data[(dataset, method, corr)]
                if cell is None:
                    print(f"  {corr:11s} : MISSING")
                    continue
                bm, blo, bhi = bootstrap_ci(list(cell.values()))
                print(f"  {corr:11s} : mean={bm:.4f}  95% CI [{blo:.4f}, {bhi:.4f}]  n={len(cell)}")
                # vs own clean
                d1, pg1, pl1, n1 = paired(cell, clean)
                print(f"      vs own clean : delta(corr-clean)={d1:+.4f}  p(corr>clean)={pg1:.4g}  "
                      f"p(corr<clean)={pl1:.4g}  n={n1}")
                # vs floor (safety-floor test): is the prior model BELOW image-only?
                d2, pg2, pl2, n2 = paired(cell, fmap)
                below = "  <-- SIGNIF BELOW FLOOR (p<0.05)" if (pl2 == pl2 and pl2 < 0.05) else ""
                print(f"      vs floor     : delta(corr-floor)={d2:+.4f}  p(corr>floor)={pg2:.4g}  "
                      f"p(corr<floor)={pl2:.4g}  n={n2}{below}")

    # --- (c) DRG vs BDE / DRG vs CC on per-case corruption-mean ---
    print("\n" + "=" * 100)
    print("Corruption-mean comparison: paired Wilcoxon on per-case MEAN over the 5 corruption cells")
    print("(per case: average of the 5 corruption-cell Dice, then paired test across cases)")
    print("=" * 100)
    for dataset in ["Pancreas", "HNTS", "GBM"]:
        # build per-case corruption-mean per method
        cmean = {}
        for method in METHODS:
            per_corr = [data[(dataset, method, c)] for c in CORRUPTIONS]
            if any(m is None for m in per_corr):
                cmean[method] = None
                continue
            cases = sorted(set.intersection(*[set(m) for m in per_corr]))
            cmean[method] = {c: float(np.mean([m[c] for m in per_corr])) for c in cases}
        print(f"\n--- {dataset} ---")
        for method in METHODS:
            if cmean[method] is None:
                print(f"  {method}: MISSING corruption cell(s)")
                continue
            pt, lo, hi = bootstrap_ci(list(cmean[method].values()))
            print(f"  {method} corruption-mean : mean={pt:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  n={len(cmean[method])}")
        if cmean["DRG"] is None:
            continue
        for other in ["BDE", "CC"]:
            if cmean[other] is None:
                continue
            d, pg, pl, n = paired(cmean["DRG"], cmean[other])
            sig = "  <-- SIGNIF (p<0.05)" if (min(pg, pl) < 0.05) else ""
            print(f"  DRG vs {other} (corruption-mean): delta(DRG-{other})={d:+.4f}  "
                  f"p(DRG>{other})={pg:.4g}  p(DRG<{other})={pl:.4g}  n={n}{sig}")


if __name__ == "__main__":
    main()
