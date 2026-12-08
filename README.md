# PriorAdapt: A Design Space for Reliability-Aware Prior Conditioning in Medical Image Segmentation

Code for the AAAI-27 paper

> Chengyin Li, Qisheng He, Doris N. Rusu, Rafi Ibn Sultan, Anna Lavrova, Anthony Doemer,
> Eric A. Mellon, Dongxiao Zhu, Kundan S. Thind.
> **PriorAdapt: A Design Space for Reliability-Aware Prior Conditioning in Medical Image Segmentation.**
> Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27), 2027.

PriorAdapt studies how a segmentation network should use a patient-specific mask prior (a previous
fraction's contour, a planning contour, a registered pre-treatment mask) whose reliability changes
from case to case. Three members of the design space are implemented on **nnU-Net v2**:
input-channel concatenation (**CC**), bottleneck dual-encoder fusion with a presence switch
(**BDE**), and dense reliability-gated decoder fusion (**DRG**). The repository also contains the
image-only reference, the adapted external baselines, the inference-time prior-corruption sweep,
and the statistics used in the paper and its supplement.

The code is an extension of nnU-Net v2: the packages here are copied into an nnU-Net v2 install
and selected by trainer class name. nnU-Net itself is not bundled.

## Layout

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

## Trainers used in the paper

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

## Requirements

See `requirements.txt`. Core: Python 3.10, PyTorch 2.6 (CUDA 12.4), nnU-Net v2, NumPy, SciPy, nibabel;
MONAI for the SwinUNETR baseline.

## Running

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

## License

Apache License 2.0 (see `LICENSE` and `NOTICE`). This code extends nnU-Net v2
(Apache-2.0, MIC-DKFZ), which remains under its own license. The HeMIS, mmFormer and RFNet
adapters are our re-implementations of the published designs for the (image, prior) setting;
the Difference Weighting block is reproduced from its Apache-2.0 upstream repository (see `NOTICE`).

## Contact

Chengyin Li (cli6@hfhs.org) and Kundan S. Thind (kthind1@hfhs.org), Department of Radiation
Oncology, Henry Ford Health.
