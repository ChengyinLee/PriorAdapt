#!/usr/bin/env python
"""Patient-clustered version of the main-family paired Wilcoxon tests.

Reuses the EXACT run mapping + IO from compute_main_significance.py so the
case-level column reproduces the reported p-values; the patient-level column
aggregates each case's Dice to its patient (mean over that patient's cases)
before the paired one-sided Wilcoxon. Existing predictions only, no inference.
"""
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_main_significance as M


def patient_id(case):
    # "<subject>_<timepoint>.nii.gz" -> "<subject>"
    return case.split("_")[0]


def to_patient(case_map):
    byp = defaultdict(list)
    for c, v in case_map.items():
        byp[patient_id(c)].append(v)
    return {p: float(np.mean(v)) for p, v in byp.items()}


def corr_mean_map(dataset, method):
    """per-case mean Dice over the 5 corruption cells (shared cases)."""
    maps = []
    for corr in M.CORRUPTIONS:
        tag = M.corr_tag(dataset, method, corr)
        path = M.csv_path_for("R", M.PRIOR_DS[dataset], M.TRAINER[method],
                              M.PLANS[dataset], tag)
        m = M.read_per_case(path)
        if m is None:
            print(f"  !! MISSING {dataset} {method} {corr}: {path}")
            return None
        maps.append(m)
    keys = set(maps[0])
    for m in maps[1:]:
        keys &= set(m)
    return {k: float(np.mean([m[k] for m in maps])) for k in keys}


def floor_map(dataset):
    path = M.csv_path_for("T", M.FLOOR_DS[dataset], M.FLOOR_TRAINER,
                          M.PLANS[dataset], M.FLOOR_CLEAN[dataset])
    return M.read_per_case(path)


def wilcox_greater(a_map, b_map):
    keys = sorted(set(a_map) & set(b_map))
    a = np.array([a_map[k] for k in keys]); b = np.array([b_map[k] for k in keys])
    if len(keys) == 0:
        return float("nan"), float("nan"), 0
    try:
        p = float(stats.wilcoxon(a, b, alternative="greater", zero_method="zsplit").pvalue)
    except ValueError:
        p = float("nan")
    return float(a.mean() - b.mean()), p, len(keys)


print("=" * 78)
print("PATIENT-CLUSTERED paired one-sided Wilcoxon (corruption-mean Dice)")
print("=" * 78)

for dataset in ["Pancreas", "GBM"]:
    print(f"\n### {dataset}")
    drg = corr_mean_map(dataset, "DRG")
    cc = corr_mean_map(dataset, "CC")
    bde = corr_mean_map(dataset, "BDE")
    if not (drg and cc and bde):
        print("  (data missing, skipping)")
        continue

    n_cases = len(set(drg) & set(cc))
    n_pat = len(set(to_patient(drg)) & set(to_patient(cc)))
    print(f"  n_cases={n_cases}  n_patients={n_pat}")

    for name, a, b in [("DRG>CC", drg, cc), ("DRG>BDE", drg, bde)]:
        d_c, p_c, nc = wilcox_greater(a, b)
        d_p, p_p, npat = wilcox_greater(to_patient(a), to_patient(b))
        print(f"  {name:8s}  case-level: delta={d_c:+.4f} p={p_c:.4g} (n={nc})"
              f"   |  patient-level: delta={d_p:+.4f} p={p_p:.4g} (n={npat})")

    # floor tests: is CC significantly BELOW floor on absence / erosion?
    fl = floor_map(dataset)
    for corr in ["absence", "erosion8"]:
        tag = M.corr_tag(dataset, "CC", corr)
        ccc = M.read_per_case(M.csv_path_for("R", M.PRIOR_DS[dataset],
                              M.TRAINER["CC"], M.PLANS[dataset], tag))
        if ccc is None or fl is None:
            continue
        d_c, p_c, nc = wilcox_greater(fl, ccc)          # floor > CC
        d_p, p_p, npat = wilcox_greater(to_patient(fl), to_patient(ccc))
        print(f"  floor>CC[{corr:9s}] case: delta={d_c:+.4f} p={p_c:.4g} (n={nc})"
              f"   |  patient: delta={d_p:+.4f} p={p_p:.4g} (n={npat})")

print("\n(HNTS omitted: each case is one patient, so case==patient level.)")
