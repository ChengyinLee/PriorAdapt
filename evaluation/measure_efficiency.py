"""Measure parameter counts, FLOPs, and inference latency for the
PriorAdapt family.

Reports four architectures per dataset:
  - imageonly  (nnU-Net v2 trainer on the image-only dataset variant)
  - CC         (nnU-Net v2 trainer on the *PriorOneHot dataset variant)
  - BDE        (DualEncoder)
  - DRG        (PriorAdaptV2)

Datasets and plans:
  D1 Pancreas  -> Dataset501_D1Pancreas / Dataset531_D1PancreasPriorOneHot, plan nnUNetPlans
  D2 HNTS      -> Dataset502_D2HNTS / Dataset532_D2HNTSPriorOneHot, plan nnUNetPlans
  D5 GBM       -> Dataset505_GBM / Dataset535_GBMPriorOneHot, plan nnUNetPlansGBM3dSmallB4Dice

Outputs `efficiency.csv` and `efficiency.json` under <repo>/results/. nnU-Net paths default to
<repo>/nnunet_data/nnUNet_{raw,preprocessed,results} unless the nnUNet_* environment variables are set.

Notes:
  - FLOPs are measured with fvcore.nn.FlopCountAnalysis on a synthetic input
    matching the configuration's plan patch size; falls back to a hook-based
    Conv/Linear counter if fvcore is unavailable. The reported number is
    multiply-accumulates (MACs).
  - Latency is the median of 50 forward passes after a 5-pass warmup; both
    fp32 and (autocast) fp16 are reported.
  - Run:
        python evaluation/measure_efficiency.py   (nnU-Net v2 installed, this repo's packages copied into it, data preprocessed)
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
NNUNET_RAW = REPO_ROOT / "nnunet_data" / "nnUNet_raw"
NNUNET_PRE = REPO_ROOT / "nnunet_data" / "nnUNet_preprocessed"
NNUNET_RES = REPO_ROOT / "nnunet_data" / "nnUNet_results"

os.environ.setdefault("nnUNet_raw", str(NNUNET_RAW))
os.environ.setdefault("nnUNet_preprocessed", str(NNUNET_PRE))
os.environ.setdefault("nnUNet_results", str(NNUNET_RES))


CASES = [
    # (dataset_id_image_only, dataset_id_priorencoded, plan_name, label)
    ("Dataset501_D1Pancreas", "Dataset531_D1PancreasPriorOneHot", "nnUNetPlans", "D1_Pancreas"),
    ("Dataset502_D2HNTS",     "Dataset532_D2HNTSPriorOneHot",     "nnUNetPlans", "D2_HNTS"),
    ("Dataset505_GBM",        "Dataset535_GBMPriorOneHot",        "nnUNetPlansGBM3dSmallB4Dice", "D5_GBM"),
]
CONFIG = "3d_fullres"


def _load_plans(dataset_id_priorencoded: str, plan_name: str):
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    plans_path = NNUNET_PRE / dataset_id_priorencoded / f"{plan_name}.json"
    if not plans_path.exists():
        raise FileNotFoundError(f"Plans not found: {plans_path}. Run preprocessing first.")
    return PlansManager(json.load(plans_path.open()))


def _load_dataset_json(dataset_id: str):
    p = NNUNET_PRE / dataset_id / "dataset.json"
    if not p.exists():
        raise FileNotFoundError(p)
    return json.load(p.open())


def _build_arch(arch: str, plans_manager, configuration_manager, num_input_channels, num_output_channels):
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    if arch in ("imageonly", "CC"):
        return nnUNetTrainer.build_network_architecture(
            plans_manager, configuration_manager, num_input_channels, num_output_channels, enable_deep_supervision=False,
        )
    if arch == "BDE":
        from nnunetv2.training.nnUNetTrainer.variants.prioradapt.nnUNetTrainerDualEncoder import nnUNetTrainerDualEncoder
        return nnUNetTrainerDualEncoder.build_network_architecture(
            plans_manager, configuration_manager, num_input_channels, num_output_channels, enable_deep_supervision=False,
        )
    if arch == "DRG":
        from nnunetv2.training.nnUNetTrainer.variants.prioradapt.nnUNetTrainerPriorAdaptV2 import nnUNetTrainerPriorAdaptV2
        return nnUNetTrainerPriorAdaptV2.build_network_architecture(
            plans_manager, configuration_manager, num_input_channels, num_output_channels, enable_deep_supervision=False,
        )
    if arch == "HeMIS":
        from nnunetv2.training.nnUNetTrainer.variants.baselines.nnUNetTrainerHeMIS import nnUNetTrainerHeMIS
        return nnUNetTrainerHeMIS.build_network_architecture(
            plans_manager, configuration_manager, num_input_channels, num_output_channels, enable_deep_supervision=False,
        )
    if arch == "MMFormer":
        from nnunetv2.training.nnUNetTrainer.variants.baselines.nnUNetTrainerMMFormer import nnUNetTrainerMMFormer
        return nnUNetTrainerMMFormer.build_network_architecture(
            plans_manager, configuration_manager, num_input_channels, num_output_channels, enable_deep_supervision=False,
        )
    raise ValueError(arch)


def _count_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def _flops(net, sample):
    """Count multiply-accumulates (MACs) per forward pass.

    Tries fvcore (best for 3D), then falls back to a hand-rolled hook-based
    Conv3d/Conv2d/Linear counter (thop's count_convNd doesn't support 3D).
    """
    try:
        from fvcore.nn import FlopCountAnalysis  # type: ignore
        return int(FlopCountAnalysis(net, sample).total())
    except ImportError:
        pass
    except Exception as e:
        print(f"[warn] fvcore failed, falling back to hook-based MACs: {e}")

    macs_acc = [0]
    hooks = []

    def conv_hook(mod, inp, out):
        # MACs = (kernel volume) * in_channels/groups * out_channels * out_spatial_volume
        kv = 1
        for k in mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size,) * 3:
            kv *= int(k)
        out_ch = int(mod.out_channels)
        in_ch = int(mod.in_channels) // int(mod.groups)
        out_spatial = 1
        for d in out.shape[2:]:
            out_spatial *= int(d)
        macs_acc[0] += kv * in_ch * out_ch * out_spatial

    def linear_hook(mod, inp, out):
        macs_acc[0] += int(mod.in_features) * int(mod.out_features) * (out.numel() // int(mod.out_features))

    import torch.nn as nn
    for m in net.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    try:
        with torch.no_grad():
            _ = net(sample)
    finally:
        for h in hooks:
            h.remove()
    return macs_acc[0]


def _latency(net, sample, iters: int = 50, warmup: int = 5, autocast: bool = False) -> dict:
    device = sample.device
    net.eval()
    with torch.no_grad():
        for _ in range(warmup):
            if autocast and device.type == "cuda":
                with torch.autocast("cuda"):
                    _ = net(sample)
            else:
                _ = net(sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings = []
        for _ in range(iters):
            t0 = time.perf_counter()
            if autocast and device.type == "cuda":
                with torch.autocast("cuda"):
                    _ = net(sample)
            else:
                _ = net(sample)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append(time.perf_counter() - t0)
    return {
        "mean_ms": 1000.0 * statistics.mean(timings),
        "median_ms": 1000.0 * statistics.median(timings),
        "stdev_ms": 1000.0 * statistics.stdev(timings),
        "n_iters": iters,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for ds_image, ds_prior, plan_name, label in CASES:
        try:
            plans_manager = _load_plans(ds_prior, plan_name)
            ds_json_prior = _load_dataset_json(ds_prior)
        except Exception as e:
            print(f"[skip] {label}: {e}")
            continue
        cfg_manager = plans_manager.get_configuration(CONFIG)
        n_in_total = len(ds_json_prior["channel_names"])  # image + K prior channels
        n_out = len(ds_json_prior["labels"])  # background + foreground

        for arch in ("imageonly", "CC", "BDE", "DRG", "HeMIS", "MMFormer"):
            in_ch = 1 if arch == "imageonly" else n_in_total
            try:
                net = _build_arch(arch, plans_manager, cfg_manager, in_ch, n_out).to(device)
            except Exception as e:
                print(f"[skip] {label}/{arch}: {e}")
                continue
            patch = tuple(int(x) for x in cfg_manager.patch_size)
            sample = torch.randn(1, in_ch, *patch, device=device)
            params = _count_params(net)
            macs = _flops(net, sample)
            lat_fp32 = _latency(net, sample, autocast=False)
            lat_fp16 = _latency(net, sample, autocast=True)
            rows.append({
                "dataset": label,
                "arch": arch,
                "patch": "x".join(str(x) for x in patch),
                "in_channels": in_ch,
                "params": params,
                "macs": macs,
                "lat_fp32_median_ms": round(lat_fp32["median_ms"], 2),
                "lat_fp16_median_ms": round(lat_fp16["median_ms"], 2),
            })
            print(rows[-1])

    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "efficiency.json").open("w") as f:
        json.dump(rows, f, indent=2)
    with (out_dir / "efficiency.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Wrote {len(rows)} rows to {out_dir}")


if __name__ == "__main__":
    main()
