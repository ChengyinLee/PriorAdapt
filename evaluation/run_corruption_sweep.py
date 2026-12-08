#!/usr/bin/env python
"""Inference-only prior-corruption sweep (paper robustness table and supplement
severity sweep).

Given a trained checkpoint and one corruption name, this script:
  1. Lists test cases from the dataset's imagesTs/ directory (channels _0000 = image,
     _0001..._000K = one-hot foreground prior, where K = #foreground classes).
  2. For each case, applies the named corruption to channels 1..K (the prior channels)
     and writes (image, corrupted-prior) pairs to a temp directory.
  3. Runs nnUNetv2_predict on the temp directory.
  4. Calls summarize_holdout_dice_hd95.py on the predictions to compute case-macro
     Dice/HD95 against labelsTs/.
  5. Writes a corruption_summary.json next to the predictions.

Supported corruptions:
    clean, absence, shift10mm, dilation8, erosion8, dropout75
plus the severity-sweep variants listed in CORRUPTIONS.

Paths: nnU-Net folders are read from the nnUNet_raw / nnUNet_preprocessed /
nnUNet_results environment variables (default <repo>/nnunet_data/...), and
nnUNetv2_predict must be on PATH.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    generate_binary_structure,
)

CORRUPTIONS = [
    "clean",
    "absence",
    "shift10mm",
    "dilation8",
    "erosion8",
    "dropout75",
    # Severity-sweep variants (supplement, "Severity Sweep"): bracket the
    # single-severity points above. Parsed generically below.
    "shift5mm",
    "shift15mm",
    "shift20mm",
    "dilation4",
    "dilation12",
    "erosion4",
    "erosion12",
    "dropout50",
    "dropout90",
]

EVAL_DIR = Path(__file__).resolve().parent
DATA_ROOT = EVAL_DIR.parent / "nnunet_data"
RAW_ROOT = Path(os.environ.get("nnUNet_raw", DATA_ROOT / "nnUNet_raw"))
PREP_ROOT = Path(os.environ.get("nnUNet_preprocessed", DATA_ROOT / "nnUNet_preprocessed"))
RES_ROOT = Path(os.environ.get("nnUNet_results", DATA_ROOT / "nnUNet_results"))
# Validation-split sweeps (method development) are written to a SEPARATE root so they can
# never be confused with frozen held-out test results.
VAL_RES_ROOT = RES_ROOT.parent / "nnUNet_val_results"


def list_cases(images_dir: Path) -> list[str]:
    """Return the unique case stems (e.g., <subject>_<timepoint>) by stripping the _0000.nii.gz suffix."""
    return sorted({p.name.removesuffix("_0000.nii.gz") for p in images_dir.glob("*_0000.nii.gz")})


def num_prior_channels(images_dir: Path, case: str) -> int:
    return sum(1 for _ in images_dir.glob(f"{case}_*.nii.gz")) - 1  # minus the image channel _0000


def corrupt_per_case(
    prior: np.ndarray,
    name: str,
    spacing_xyz: tuple[float, float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """prior: (K, X, Y, Z) binary one-hot foreground channels.

    Returns a corrupted copy of the same shape and dtype.
    """
    if name == "clean":
        return prior.copy()
    if name == "absence":
        return np.zeros_like(prior)
    if name.startswith("shift") and name.endswith("mm"):
        # Shift along x axis by ceil(<mm> / spacing_x) voxels. shift10mm -> 10mm.
        mm = float(name[len("shift"):-len("mm")])
        sx = float(spacing_xyz[0]) if spacing_xyz[0] > 0 else 1.0
        shift_vox = max(1, int(round(mm / sx)))
        out = np.zeros_like(prior)
        out[:, shift_vox:, :, :] = prior[:, :-shift_vox, :, :]
        return out
    if name.startswith("dilation"):
        radius = int(name[len("dilation"):])  # dilation8 -> 8
        struct = generate_binary_structure(3, 1)
        return np.stack(
            [
                binary_dilation(prior[c] > 0, structure=struct, iterations=radius).astype(prior.dtype)
                for c in range(prior.shape[0])
            ]
        )
    if name.startswith("erosion"):
        radius = int(name[len("erosion"):])  # erosion8 -> 8
        struct = generate_binary_structure(3, 1)
        return np.stack(
            [
                binary_erosion(prior[c] > 0, structure=struct, iterations=radius).astype(prior.dtype)
                for c in range(prior.shape[0])
            ]
        )
    if name.startswith("dropout"):
        frac = float(name[len("dropout"):]) / 100.0  # dropout75 -> 0.75
        # Per-voxel dropout: for each channel, drop <frac> of foreground voxels independently.
        out = prior.copy()
        for c in range(prior.shape[0]):
            fg = prior[c] > 0
            n_fg = int(fg.sum())
            if n_fg == 0:
                continue
            fg_idx = np.flatnonzero(fg.ravel())
            keep_n = max(1, n_fg - int(round(frac * n_fg)))
            keep_pos = rng.choice(n_fg, size=keep_n, replace=False)
            keep_flat_idx = fg_idx[keep_pos]
            new_chan = np.zeros(prior[c].size, dtype=prior.dtype)
            new_chan[keep_flat_idx] = prior[c].ravel()[keep_flat_idx]
            out[c] = new_chan.reshape(prior[c].shape)
        return out
    raise ValueError(f"Unknown corruption {name!r}")


def load_prior(images_dir: Path, case: str, n_prior: int) -> tuple[np.ndarray, nib.Nifti1Image]:
    """Load all K prior channels for a case as (K, X, Y, Z). Returns the array and the
    reference NIfTI of channel 1 (used to copy affine/header when writing corrupted output).
    """
    chans: list[np.ndarray] = []
    ref = nib.load(str(images_dir / f"{case}_0001.nii.gz"))
    for k in range(1, n_prior + 1):
        chans.append(nib.load(str(images_dir / f"{case}_{k:04d}.nii.gz")).get_fdata())
    return np.stack(chans).astype(np.float32), ref


def save_prior(out_dir: Path, case: str, prior: np.ndarray, ref: nib.Nifti1Image) -> None:
    K = prior.shape[0]
    for k in range(K):
        nib.save(
            nib.Nifti1Image(prior[k].astype(np.float32), ref.affine, ref.header),
            str(out_dir / f"{case}_{k+1:04d}.nii.gz"),
        )


def link_image(out_dir: Path, case: str, src_dir: Path) -> None:
    src = src_dir / f"{case}_0000.nii.gz"
    dst = out_dir / f"{case}_0000.nii.gz"
    if dst.exists():
        dst.unlink()
    os.symlink(src, dst)


def run_predict(
    temp_in: Path,
    temp_out: Path,
    dataset_id: int,
    trainer: str,
    plans: str,
    fold: int,
    gpu: int,
    checkpoint_name: str,
) -> None:
    """Invoke nnUNetv2_predict via subprocess."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["nnUNet_raw"] = str(RAW_ROOT)
    env["nnUNet_preprocessed"] = str(PREP_ROOT)
    env["nnUNet_results"] = str(RES_ROOT)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    cmd = [
        shutil.which("nnUNetv2_predict") or "nnUNetv2_predict",
        "-d", str(dataset_id),
        "-i", str(temp_in),
        "-o", str(temp_out),
        "-tr", trainer,
        "-c", "3d_fullres",
        "-p", plans,
        "-f", str(fold),
        "-chk", checkpoint_name,
        "-npp", "2",
        "-nps", "2",
    ]
    print(f"  predict: CUDA_VISIBLE_DEVICES={gpu} {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True)


def run_summary(pred_dir: Path, label_dir: Path, dataset_json: Path, out_root: Path) -> dict:
    summary_json = out_root / "dice_hd95_summary.json"
    summary_csv = out_root / "dice_hd95_per_case.csv"
    cmd = [
        sys.executable,
        str(EVAL_DIR / "summarize_holdout_dice_hd95.py"),
        "--pred-dir", str(pred_dir),
        "--label-dir", str(label_dir),
        "--dataset-json", str(dataset_json),
        "--out-json", str(summary_json),
        "--out-csv", str(summary_csv),
        "--quiet",
    ]
    subprocess.run(cmd, check=True)
    return json.loads(summary_json.read_text())


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir-name", required=True, help="e.g. Dataset531_D1PancreasPriorOneHot")
    p.add_argument("--dataset-id", type=int, required=True)
    p.add_argument("--trainer", required=True)
    p.add_argument("--plans", required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--checkpoint-name", default="checkpoint_best.pth")
    p.add_argument("--corruption", choices=CORRUPTIONS, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out-tag", required=True, help="Subdir name under <results root>/<dataset_dir>/<trainer>__<plans>__3d_fullres/ (nnUNet_results for --split test, nnUNet_val_results for --split val)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--split",
        choices=["test", "val"],
        default="test",
        help="test = frozen held-out imagesTs (paper numbers). "
             "val = fold-<fold> validation cases from imagesTr, written under "
             "nnUNet_val_results/. Use val for ALL method development.",
    )
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)

    raw_dir = RAW_ROOT / args.dataset_dir_name
    dataset_json = raw_dir / "dataset.json"

    if args.split == "val":
        # Development split: fold-N validation cases live in imagesTr/labelsTr and are
        # enumerated by nnU-Net's splits_final.json. Outputs go to a separate results root.
        images_dir = raw_dir / "imagesTr"
        labels_dir = raw_dir / "labelsTr"
        splits_path = PREP_ROOT / args.dataset_dir_name / "splits_final.json"
        if not splits_path.is_file():
            print(f"ERROR: splits_final.json not found at {splits_path}", file=sys.stderr)
            return 2
        splits = json.loads(splits_path.read_text())
        if args.fold >= len(splits):
            print(f"ERROR: fold {args.fold} not in splits_final.json", file=sys.stderr)
            return 2
        cases = sorted(splits[args.fold]["val"])
        results_root = VAL_RES_ROOT
    else:
        images_dir = raw_dir / "imagesTs"
        labels_dir = raw_dir / "labelsTs"
        cases = list_cases(images_dir)
        results_root = RES_ROOT

    if not images_dir.is_dir():
        print(f"ERROR: {images_dir} not found", file=sys.stderr)
        return 2

    if not cases:
        print(f"ERROR: no {args.split} cases under {images_dir}", file=sys.stderr)
        return 2

    missing = [c for c in cases if not (images_dir / f"{c}_0000.nii.gz").is_file()]
    if missing:
        print(f"ERROR: {len(missing)} {args.split} cases missing image channel, e.g. {missing[:3]}", file=sys.stderr)
        return 2

    n_prior = num_prior_channels(images_dir, cases[0])
    print(f"[{args.corruption}] {len(cases)} cases, {n_prior} prior channels", flush=True)

    out_root = (
        results_root
        / args.dataset_dir_name
        / f"{args.trainer}__{args.plans}__3d_fullres"
        / args.out_tag
    )
    out_root.mkdir(parents=True, exist_ok=True)
    pred_dir = out_root / "predictions"
    pred_dir.mkdir(exist_ok=True)

    # Build the corrupted input directory.
    with tempfile.TemporaryDirectory(prefix=f"corrupt_{args.corruption}_") as tmp:
        tmp_in = Path(tmp) / "imagesIn"
        tmp_in.mkdir()

        for case in cases:
            link_image(tmp_in, case, images_dir)
            if n_prior == 0:
                # Image-only dataset (no prior channels): the model is prior-invariant, so
                # there is nothing to corrupt -- the linked image alone is the full input.
                pass
            else:
                prior, ref = load_prior(images_dir, case, n_prior)
                spacing_xyz = tuple(float(s) for s in nib.load(str(images_dir / f"{case}_0000.nii.gz")).header.get_zooms()[:3])
                corrupted = corrupt_per_case(prior, args.corruption, spacing_xyz, rng)
                save_prior(tmp_in, case, corrupted, ref)

        # Run nnU-Net inference on the corrupted inputs.
        run_predict(
            temp_in=tmp_in,
            temp_out=pred_dir,
            dataset_id=args.dataset_id,
            trainer=args.trainer,
            plans=args.plans,
            fold=args.fold,
            gpu=args.gpu,
            checkpoint_name=args.checkpoint_name,
        )

    # Summarize Dice/HD95 with the existing pipeline.
    summary = run_summary(pred_dir, labels_dir, dataset_json, out_root)

    # Write a top-level corruption_summary.json with the case-macro fields a paper-table writer needs.
    macro = summary.get("macro_average", {})
    out_summary = {
        "corruption": args.corruption,
        "dataset_dir_name": args.dataset_dir_name,
        "trainer": args.trainer,
        "plans": args.plans,
        "fold": args.fold,
        "checkpoint_name": args.checkpoint_name,
        "out_tag": args.out_tag,
        "num_cases": summary.get("num_cases"),
        "case_macro_dice_mean": macro.get("dice_mean"),
        "case_macro_dice_std": macro.get("dice_std_across_labels"),
        "case_macro_hd95_mean": macro.get("hd95_mean"),
        "case_macro_hd95_std": macro.get("hd95_std_across_labels"),
        "per_label": summary.get("per_label"),
    }
    (out_root / "corruption_summary.json").write_text(json.dumps(out_summary, indent=2))
    print(
        f"[{args.corruption}] dice_mean={macro.get('dice_mean'):.4f} +/- "
        f"{macro.get('dice_std_across_labels'):.4f}  hd95_mean={macro.get('hd95_mean'):.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
