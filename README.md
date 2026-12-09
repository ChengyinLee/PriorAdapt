<div align="center">

# PriorAdapt

### A Design Space for Reliability-Aware Prior Conditioning in Medical Image Segmentation

**AAAI 2027** · Montréal, Canada

Chengyin Li<sup>1*</sup> · Qisheng He<sup>1</sup> · Doris N. Rusu<sup>1</sup> · Rafi Ibn Sultan<sup>2</sup> · Anna Lavrova<sup>1</sup> · Anthony Doemer<sup>1</sup> · Eric A. Mellon<sup>1,3,4</sup> · Dongxiao Zhu<sup>2,5</sup> · Kundan S. Thind<sup>1*</sup>

<sup>1</sup>Department of Radiation Oncology, Henry Ford Health · <sup>2</sup>Department of Computer Science and <sup>5</sup>Institute for AI and Data Science, Wayne State University · <sup>3</sup>Henry Ford Health + Michigan State University Health Sciences · <sup>4</sup>Department of Radiology, Michigan State University · <sup>*</sup>Corresponding authors

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-2265B0)](#citation)
[![nnU-Net v2](https://img.shields.io/badge/built%20on-nnU--Net%20v2-211F5E)](https://github.com/MIC-DKFZ/nnUNet)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-2C8ECD)](requirements.txt)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-6E6E6E)](LICENSE)

</div>

<p align="center">
  <img src="assets/figure1_prioradapt_family.png" width="100%" alt="The three PriorAdapt members: CC, BDE and DRG">
</p>
<p align="center"><sub><b>The three PriorAdapt members</b> (paper Figure 1). Image pathway in blue, prior pathway in orange, gating in green.</sub></p>

## TL;DR

In adaptive radiotherapy, each new scan often comes with a patient-specific **mask prior**: a
previous fraction's contour, a planning contour or a registered pre-treatment mask. Its reliability
changes from case to case: accurate, stale, misregistered or absent. PriorAdapt asks how a
segmentation network should use such a prior.

- **Design space.** Prior conditioning is organized along three axes (where the prior enters, how
  its contribution is gated, and how the prior pathway falls back when the prior is absent), with
  three members built on nnU-Net v2: input concatenation (**CC**), a bottleneck dual encoder with a
  presence switch (**BDE**), and dense reliability-gated decoder fusion (**DRG**).
- **Safety floor.** Every member is compared with a separately trained image-only nnU-Net under the
  clean prior and five inference-time prior corruptions on three adaptive-radiotherapy benchmarks.
- **Finding.** CC has the best clean-prior Dice but falls below the image-only floor in **11 of 15**
  corrupted cells; the presence-aware BDE and DRG show **no meaningful floor violation**. Pick the
  mechanism by how the prior fails, and report degraded-prior reliability, not clean-prior accuracy
  alone.

## News

- **Dec 2026**: code released, covering every trainer, baseline, corruption and statistic in the paper.
- **2026**: PriorAdapt accepted at AAAI-27.

## Results

Held-out case-macro foreground Dice from the paper (Tables 1 and 2). MCD is the mean over the clean
prior and the five corruptions (absence, shift ~10 mm, dilation r = 8, erosion r = 8, foreground
dropout 75%). "Below floor" counts the 15 corrupted cells (3 datasets × 5 corruptions) under the
image-only reference: any drop, and drops larger than one patient-level standard error.

<div align="center">

| Method | Clean Dice<br>Pancreas | Clean Dice<br>HNTS | Clean Dice<br>GBM | MCD<br>Pancreas | MCD<br>HNTS | MCD<br>GBM | Below floor<br>any / > 1 SE |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Image-only nnU-Net (floor) | 0.8860 | 0.3755 | 0.6536 | – | – | – | – |
| PriorAdapt-CC | **0.8889** | **0.6478** | **0.8067** | 0.8836 | 0.3820 | 0.6500 | 11 / 4 |
| PriorAdapt-BDE | 0.8872 | 0.5441 | 0.6648 | **0.8869** | 0.4661 | **0.6512** | **3** / **0** |
| PriorAdapt-DRG | 0.8885 | 0.6049 | 0.6943 | **0.8869** | **0.5044** | 0.6437 | 6 / **0** |

</div>

<p align="center">
  <img src="assets/figure3_safety_floor.png" width="100%" alt="HNTS degradation under prior corruption and the clean-prior versus robustness Pareto view">
</p>
<p align="center"><sub><b>The safety floor on HNTS</b> (paper Figure 3). (a) CC collapses below the image-only floor under absence, shift and erosion, while BDE and DRG hold near or above it. (b) CC trades robustness for clean accuracy; DRG, DW-Adapter and RFNet form the upper-right Pareto cluster.</sub></p>

### Which design to use

| How the prior fails | Mechanism | Evidence in the paper |
|:--|:--|:--|
| Clean and informative | Input concatenation (**CC**) | Best clean-prior Dice on all three datasets |
| May be absent | Presence switch (**BDE**), the low-cost default | No meaningful floor violation; a presence channel on CC lifts GBM MCD to 0.707 (Table 3) |
| Present but locally wrong | Dense per-voxel gating (**DRG**) | Leads HNTS MCD (0.504 vs 0.382 for CC, *p* = 1.3 × 10<sup>−5</sup>); DRG vs BDE is not significant (*p* ≥ 0.15) |

## Getting started

The code is an extension of nnU-Net v2: the packages here are copied into an nnU-Net v2 install and
selected by trainer class name. nnU-Net itself is not bundled.

**Requirements.** See `requirements.txt`. Core: Python 3.10, PyTorch 2.6 (CUDA 12.4), nnU-Net v2,
NumPy, SciPy, nibabel; MONAI for the SwinUNETR baseline.

1. Install nnU-Net v2 and set `nnUNet_raw` / `nnUNet_preprocessed` / `nnUNet_results`.
2. Copy `prioradapt/` and `baselines/` into `nnunetv2/training/nnUNetTrainer/variants/`, and
   `optimizer/nnUNetTrainerFastBudget.py` into `nnunetv2/training/nnUNetTrainer/variants/optimizer/`.
   nnU-Net finds trainers by class name.
3. Prepare two nnU-Net datasets per benchmark: an image-only dataset (channel `_0000` = image) and a
   prior dataset (channel `_0000` = image, channels `_0001` to `_000K` = one-hot foreground prior,
   K = number of foreground classes). Plan and preprocess them with nnU-Net (`3d_fullres`); GBM
   uses a tuned plan described in the supplement.
4. Train, e.g.:
   ```
   nnUNetv2_train <PRIOR_DATASET_ID> 3d_fullres 0 -tr nnUNetTrainerPriorAdaptV2_FastAdamW150_BS2x   # DRG
   nnUNetv2_train <PRIOR_DATASET_ID> 3d_fullres 0 -tr nnUNetTrainerDualEncoder_FastAdamW150_BS2x    # BDE
   nnUNetv2_train <PRIOR_DATASET_ID> 3d_fullres 0 -tr nnUNetTrainer_FastAdamW150_BS2x               # CC
   nnUNetv2_train <IMAGE_DATASET_ID> 3d_fullres 0 -tr nnUNetTrainer_FastAdamW150_BS2x               # image-only
   ```
5. Run the corruption sweep on the held-out test set (`imagesTs` / `labelsTs`), once per corruption:
   ```
   python evaluation/run_corruption_sweep.py --dataset-dir-name <DatasetXXX_Name> --dataset-id <XXX> \
       --trainer nnUNetTrainerPriorAdaptV2_FastAdamW150_BS2x --plans nnUNetPlans \
       --corruption shift10mm --out-tag corruption_shift10mm
   ```
   Per-case Dice/HD95 are written to
   `nnUNet_results/<dataset>/<trainer>__<plans>__3d_fullres/<out-tag>/dice_hd95_per_case.csv`.
   Use `--split val` for any method development; it reads the fold's validation cases and writes to
   a separate `nnUNet_val_results/` folder.
6. Statistics: set `PRIORADAPT_DATA` to the folder holding `nnUNet_results/` and
   `nnUNet_test_results/`, edit the run tags at the top of `compute_main_significance.py` to point
   at your runs, then run `compute_main_significance.py` and `patient_level_significance.py`.

**Mean Condition Dice (MCD)**, the paper's robustness summary, is the unweighted mean of the clean
cell and the five corruption cells (absence, shift10mm, dilation8, erosion8, dropout75).

<details>
<summary><b>Trainers used in the paper</b></summary>

Every trainer below uses the matched schedule: AdamW, weight decay 1e-4, cosine decay to 1e-6 over
150 epochs, 250 training and 20 validation iterations per epoch, and twice the nnU-Net plan batch
size. The learning rate is 3e-4 for all prior-conditioned trainers and external baselines, and 5e-4
for the plain nnU-Net trainer `nnUNetTrainer_FastAdamW150_BS2x` (image-only reference and CC).

| Paper | Trainer (`-tr`) | Dataset |
|---|---|---|
| Image-only nnU-Net reference | `nnUNetTrainer_FastAdamW150_BS2x` | image only |
| PriorAdapt-CC | `nnUNetTrainer_FastAdamW150_BS2x` | image + prior |
| PriorAdapt-BDE | `nnUNetTrainerDualEncoder_FastAdamW150_BS2x` | image + prior |
| PriorAdapt-DRG | `nnUNetTrainerPriorAdaptV2_FastAdamW150_BS2x` | image + prior |
| DRG ablations: − dense fusion, − curriculum, − reliability loss, − stochastic policy | `nnUNetTrainerPriorAdaptV2{NoDense,NoCurr,NoRel,NoPolicy}_FastAdamW150_BS2x` | image + prior |
| GBM DRG tuning study (`D5` = GBM) | `nnUNetTrainerPriorAdaptV2_D5{Concat,Warm,KD,Wide,MildPol,PathLR,Stage3,TwoPhase}_FastAdamW150_BS2x` | image + prior |
| CC + Stoch | `nnUNetTrainerCCStochPol_FastAdamW150_BS2x` | image + prior |
| CC + presence | `nnUNetTrainerCCPresence_FastAdamW150_BS2x` | image + prior |
| HeMIS / mmFormer / RFNet (native policy) | `nnUNetTrainer{HeMIS,MMFormer,RFNet}_FastAdamW150_BS2x` | image + prior |
| HeMIS / mmFormer / RFNet (matched policy) | `nnUNetTrainer{HeMIS,MMFormer,RFNet}Stoch_FastAdamW150_BS2x` | image + prior |
| DW-Adapter | `nnUNetTrainerDW_FastAdamW150_BS2x` | image + prior |
| SwinUNETR | `nnUNetTrainerSwinUNETR_FastAdamW150_BS2x` | image only |

The `D5Warm` and `D5KD` variants load the CC model of the same dataset and fold as a teacher
(`nnUNet_results/<dataset>/nnUNetTrainer_FastAdamW150_BS2x__<plans>__3d_fullres/fold_<f>/checkpoint_final.pth`),
so train CC first.

</details>

<details>
<summary><b>Repository layout</b></summary>

```
prioradapt/                              -> nnunetv2/training/nnUNetTrainer/variants/prioradapt/
  common.py                              reduced-width prior encoder; presence switch m
                                         (prior_presence_mask); reliability gate (ReliabilityGate);
                                         gated cross-attention
  prior_conditioned_unet.py              PriorAdapt-BDE network (bottleneck dual-encoder + presence switch)
  dense_gated_unet.py                    PriorAdapt-DRG network (dense reliability-gated decoder fusion)
  prior_conditioned_trainers.py          shared training base: stochastic drop/corrupt/clean prior
                                         policy, curriculum, agreement-target auxiliary loss (Eq. 4)
  nnUNetTrainerDualEncoder.py            BDE base trainer
  nnUNetTrainerPriorAdaptV2.py           DRG base trainer (+ input-concat DRG network)
  nnUNetTrainerPriorAdaptFastBudget.py   matched-schedule BDE and DRG trainers, DRG component
                                         ablations, GBM DRG tuning study
  nnUNetTrainerCCStochPol.py             CC + stochastic policy (training-distribution control)
  nnUNetTrainerCCPresence.py             CC + presence channel
optimizer/                               -> nnunetv2/training/nnUNetTrainer/variants/optimizer/
  nnUNetTrainerFastBudget.py             plain nnU-Net trainer used for the image-only reference
                                         and for PriorAdapt-CC
baselines/                               -> nnunetv2/training/nnUNetTrainer/variants/baselines/
                                         adapted external baselines: HeMIS, mmFormer, RFNet,
                                         DW-Adapter, SwinUNETR (image-only); matched-policy variants
evaluation/                              standalone scripts
  run_corruption_sweep.py                inference-time prior corruptions: clean, absence, shift10mm,
                                         dilation8, erosion8, dropout75 (+ severity-sweep variants)
  summarize_holdout_dice_hd95.py         per-case foreground Dice + HD95 -> dice_hd95_per_case.csv
  compute_main_significance.py           bootstrap 95% CIs (10k resamples, seed 42) and paired
                                         Wilcoxon tests (vs the image-only floor, vs own clean cell,
                                         DRG vs BDE/CC)
  patient_level_significance.py          patient-clustered version (cases averaged per patient first)
  measure_efficiency.py                  parameters, MACs and latency (supplement efficiency table:
                                         median of 50 forward passes after 5 warmup passes)
results/
  significance_analysis.txt              output of compute_main_significance.py for the paper's runs
```

</details>

## Data

The Pancreas and GBM cohorts are institutional data used under IRB approval and cannot be shared.
HNTS is the public HNTS-MRG 2024 challenge training set (Wahid et al., 2025), available from the
challenge organisers under its CC BY-NC 4.0 licence. No imaging data or trained weights are
included in this repository.

## Citation

```bibtex
@inproceedings{li2027prioradapt,
  title     = {{PriorAdapt}: A Design Space for Reliability-Aware Prior Conditioning in Medical Image Segmentation},
  author    = {Li, Chengyin and He, Qisheng and Rusu, Doris N. and Sultan, Rafi Ibn and Lavrova, Anna and
               Doemer, Anthony and Mellon, Eric A. and Zhu, Dongxiao and Thind, Kundan S.},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

This work was supported in part by the U.S. National Science Foundation (NSF) under Award Number
2504264 and by the National Institutes of Health (NIH) under Award Numbers R61EY037504 and
R37CA262510 (National Cancer Institute). It also used resources provided through the National
Artificial Intelligence Research Resource (NAIRR) Pilot under Project NAIRR260014. PriorAdapt builds
on [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet).

## License

Apache License 2.0 (see `LICENSE` and `NOTICE`). This code extends nnU-Net v2
(Apache-2.0, MIC-DKFZ), which remains under its own license. The HeMIS, mmFormer and RFNet
adapters are our re-implementations of the published designs for the (image, prior) setting;
the Difference Weighting block is reproduced from its Apache-2.0 upstream repository (see `NOTICE`).

## Contact

Chengyin Li (cli6@hfhs.org) and Kundan S. Thind (kthind1@hfhs.org), Department of Radiation
Oncology, Henry Ford Health.
