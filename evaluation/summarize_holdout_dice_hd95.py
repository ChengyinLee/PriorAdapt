#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage


def dice_score(pred: np.ndarray, ref: np.ndarray) -> float:
    pred_count = int(pred.sum())
    ref_count = int(ref.sum())
    if pred_count == 0 and ref_count == 0:
        return 1.0
    denom = pred_count + ref_count
    if denom == 0:
        return float("nan")
    return float(2 * np.logical_and(pred, ref).sum() / denom)


def surface(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    structure = ndimage.generate_binary_structure(mask.ndim, 1)
    eroded = ndimage.binary_erosion(mask, structure=structure, border_value=0)
    return np.logical_xor(mask, eroded)


def crop_to_union(pred: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    union = np.logical_or(pred, ref)
    if not union.any():
        return pred, ref
    coords = np.where(union)
    slices = []
    for axis, axis_coords in enumerate(coords):
        start = max(0, int(axis_coords.min()) - 1)
        stop = min(union.shape[axis], int(axis_coords.max()) + 2)
        slices.append(slice(start, stop))
    crop = tuple(slices)
    return pred[crop], ref[crop]


def hd95(pred: np.ndarray, ref: np.ndarray, spacing: tuple[float, ...]) -> float:
    if not pred.any() and not ref.any():
        return 0.0
    if not pred.any() or not ref.any():
        return float("nan")

    pred, ref = crop_to_union(pred, ref)
    pred_surface = surface(pred)
    ref_surface = surface(ref)
    if not pred_surface.any() or not ref_surface.any():
        return float("nan")

    dt_ref = ndimage.distance_transform_edt(~ref_surface, sampling=spacing)
    dt_pred = ndimage.distance_transform_edt(~pred_surface, sampling=spacing)
    distances = np.concatenate([dt_ref[pred_surface], dt_pred[ref_surface]])
    if distances.size == 0:
        return float("nan")
    return float(np.percentile(distances, 95))


def finite_mean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def finite_std(values: list[float]) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.std(ddof=1)) if arr.size > 1 else 0.0 if arr.size == 1 else float("nan")


def load_labels(dataset_json: Path) -> dict[str, int]:
    data = json.loads(dataset_json.read_text())
    labels = {}
    for name, value in data["labels"].items():
        if name == "background":
            continue
        if isinstance(value, list):
            continue
        labels[name] = int(value)
    return dict(sorted(labels.items(), key=lambda item: item[1]))


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True, type=Path)
    parser.add_argument("--label-dir", required=True, type=Path)
    parser.add_argument("--dataset-json", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--out-csv", required=True, type=Path)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    labels = load_labels(args.dataset_json)
    pred_files = sorted(args.pred_dir.glob("*.nii.gz"))
    if not pred_files:
        raise RuntimeError(f"No predictions found in {args.pred_dir}")

    rows = []
    by_label = {name: {"dice": [], "hd95": []} for name in labels}
    case_macro_dice = []
    case_macro_hd95 = []

    for pred_file in pred_files:
        ref_file = args.label_dir / pred_file.name
        if not ref_file.exists():
            raise FileNotFoundError(ref_file)
        pred_img = nib.load(str(pred_file))
        ref_img = nib.load(str(ref_file))
        pred_data = np.asanyarray(pred_img.dataobj).astype(np.int16, copy=False)
        ref_data = np.asanyarray(ref_img.dataobj).astype(np.int16, copy=False)
        spacing = tuple(float(v) for v in ref_img.header.get_zooms()[: pred_data.ndim])

        case_record = {"case": pred_file.name}
        case_dice = []
        case_hd95 = []
        for label_name, label_value in labels.items():
            pred_mask = pred_data == label_value
            ref_mask = ref_data == label_value
            dsc = dice_score(pred_mask, ref_mask)
            h95 = hd95(pred_mask, ref_mask, spacing)
            by_label[label_name]["dice"].append(dsc)
            by_label[label_name]["hd95"].append(h95)
            case_dice.append(dsc)
            case_hd95.append(h95)
            rows.append(
                {
                    "case": pred_file.name,
                    "label": label_name,
                    "label_value": label_value,
                    "dice": dsc,
                    "hd95": h95,
                    "pred_voxels": int(pred_mask.sum()),
                    "ref_voxels": int(ref_mask.sum()),
                }
            )
            case_record[f"{label_name}_dice"] = dsc
            case_record[f"{label_name}_hd95"] = h95
        case_macro_dice.append(finite_mean(case_dice))
        case_macro_hd95.append(finite_mean(case_hd95))

    per_label = {}
    for label_name, values in by_label.items():
        per_label[label_name] = {
            "dice_mean": finite_mean(values["dice"]),
            "dice_std": finite_std(values["dice"]),
            "hd95_mean": finite_mean(values["hd95"]),
            "hd95_std": finite_std(values["hd95"]),
            "n": len(values["dice"]),
        }

    macro_dice_means = [v["dice_mean"] for v in per_label.values()]
    macro_hd95_means = [v["hd95_mean"] for v in per_label.values()]
    summary = {
        "pred_dir": str(args.pred_dir),
        "label_dir": str(args.label_dir),
        "dataset_json": str(args.dataset_json),
        "num_cases": len(pred_files),
        "labels": labels,
        "per_label": per_label,
        "macro_average": {
            "dice_mean": finite_mean(macro_dice_means),
            "dice_std_across_labels": finite_std(macro_dice_means),
            "hd95_mean": finite_mean(macro_hd95_means),
            "hd95_std_across_labels": finite_std(macro_hd95_means),
        },
        "case_macro_average": {
            "dice_mean": finite_mean(case_macro_dice),
            "dice_std": finite_std(case_macro_dice),
            "hd95_mean": finite_mean(case_macro_hd95),
            "hd95_std": finite_std(case_macro_hd95),
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(json_safe(summary), indent=2) + "\n")

    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case", "label", "label_value", "dice", "hd95", "pred_voxels", "ref_voxels"],
        )
        writer.writeheader()
        writer.writerows(rows)

    if not args.quiet:
        print(json.dumps(json_safe(summary), indent=2))


if __name__ == "__main__":
    main()
