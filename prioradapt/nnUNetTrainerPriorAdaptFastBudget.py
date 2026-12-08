"""Matched-schedule PriorAdapt trainers used in the paper.

All classes here use AdamW (base lr 3e-4, weight decay 1e-4), cosine decay to 1e-6 over
150 epochs, 250/20 train/val iterations per epoch, and (``_BS2x``) twice the nnU-Net
plan batch size. Contents: BDE and DRG under this schedule, the DRG component
ablations, and the eight variants of the GBM DRG tuning study (class names use
``D5`` for GBM)."""

from __future__ import annotations

import torch
from torch import autocast
from torch.optim.lr_scheduler import CosineAnnealingLR

from nnunetv2.training.nnUNetTrainer.variants.prioradapt.nnUNetTrainerDualEncoder import (
    nnUNetTrainerDualEncoder,
)
from nnunetv2.utilities.helpers import dummy_context
from nnunetv2.training.nnUNetTrainer.variants.prioradapt.nnUNetTrainerPriorAdaptV2 import (
    nnUNetTrainerPriorAdaptV2,
)


class _PriorAdaptFastAdamWMixin:
    FAST_NAME = "PriorAdaptFastAdamW"
    FAST_NUM_EPOCHS = 150
    FAST_NUM_ITERATIONS_PER_EPOCH = 250
    FAST_NUM_VAL_ITERATIONS_PER_EPOCH = 20
    FAST_INITIAL_LR = 3e-4
    FAST_WEIGHT_DECAY = 1e-4
    FAST_ETA_MIN = 1e-6

    def _apply_fast_adamw_budget(self) -> None:
        self.initial_lr = float(self.FAST_INITIAL_LR)
        self.weight_decay = float(self.FAST_WEIGHT_DECAY)
        self.num_epochs = int(self.FAST_NUM_EPOCHS)
        self.num_iterations_per_epoch = int(self.FAST_NUM_ITERATIONS_PER_EPOCH)
        self.num_val_iterations_per_epoch = int(self.FAST_NUM_VAL_ITERATIONS_PER_EPOCH)
        self.print_to_log_file(
            f"Using {self.FAST_NAME}: optimizer=AdamW, scheduler=CosineAnnealingLR, "
            f"lr={self.initial_lr:g}, weight_decay={self.weight_decay:g}, "
            f"epochs={self.num_epochs}, iter/epoch={self.num_iterations_per_epoch}, "
            f"val_iter/epoch={self.num_val_iterations_per_epoch}, eta_min={self.FAST_ETA_MIN:g}",
            also_print_to_console=True,
        )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.initial_lr,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        lr_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.num_epochs,
            eta_min=self.FAST_ETA_MIN,
        )
        return optimizer, lr_scheduler


class nnUNetTrainerPriorAdaptV2_FastAdamW150(_PriorAdaptFastAdamWMixin, nnUNetTrainerPriorAdaptV2):
    FAST_NAME = "nnUNetTrainerPriorAdaptV2_FastAdamW150"
    FAST_NUM_EPOCHS = 150
    FAST_NUM_ITERATIONS_PER_EPOCH = 250
    FAST_NUM_VAL_ITERATIONS_PER_EPOCH = 20
    FAST_INITIAL_LR = 3e-4

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._apply_fast_adamw_budget()


class _PriorAdaptV2BatchSizeMultiplierMixin:
    BATCH_SIZE_MULTIPLIER = 2.0

    def _set_batch_size_and_oversample(self):
        super()._set_batch_size_and_oversample()
        multiplier = float(self.BATCH_SIZE_MULTIPLIER)
        if abs(multiplier - 1.0) > 1e-6:
            self.batch_size = max(1, int(round(float(self.batch_size) * multiplier)))
            self.print_to_log_file(
                f"Using batch_size_multiplier={multiplier:g}; batch_size={self.batch_size}",
                also_print_to_console=True,
            )


class nnUNetTrainerPriorAdaptV2_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerPriorAdaptV2_FastAdamW150,
):
    FAST_NAME = "nnUNetTrainerPriorAdaptV2_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0


# =============================================================================
# PriorAdapt-BDE (DualEncoder) under the matched schedule.
# =============================================================================


class nnUNetTrainerDualEncoder_FastAdamW150(
    _PriorAdaptFastAdamWMixin, nnUNetTrainerDualEncoder
):
    FAST_NAME = "nnUNetTrainerDualEncoder_FastAdamW150"
    FAST_NUM_EPOCHS = 150
    FAST_NUM_ITERATIONS_PER_EPOCH = 250
    FAST_NUM_VAL_ITERATIONS_PER_EPOCH = 20
    FAST_INITIAL_LR = 3e-4

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._apply_fast_adamw_budget()


class nnUNetTrainerDualEncoder_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerDualEncoder_FastAdamW150,
):
    """PriorAdapt-BDE trained under the matched schedule:
    AdamW lr=3e-4, cosine to eta_min=1e-6, 150 epochs, 250 iter/epoch, 20 val iter/epoch,
    batch size = nnU-Net plan size * 2. Used for D1, D2, and D5 (with the GBM plan)."""

    FAST_NAME = "nnUNetTrainerDualEncoder_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0


# =============================================================================
# Component ablations of PriorAdapt-DRG (supplement, component-ablation tables).
# Each ablation removes exactly one component and is otherwise identical to
# nnUNetTrainerPriorAdaptV2_FastAdamW150_BS2x. All four use the same matched
# 150-epoch AdamW/cosine BS2x schedule.
# =============================================================================


class nnUNetTrainerPriorAdaptV2NoDense_FastAdamW150_BS2x(
    nnUNetTrainerPriorAdaptV2_FastAdamW150_BS2x
):
    """Ablation: remove dense reliability-gated fusion at decoder stages 1 and 2.
    Only the stage-0 8-token global-token cross-attention remains."""

    FAST_NAME = "nnUNetTrainerPriorAdaptV2NoDense_FastAdamW150_BS2x"
    DENSE_STAGES = ()


class nnUNetTrainerPriorAdaptV2NoCurr_FastAdamW150_BS2x(
    nnUNetTrainerPriorAdaptV2_FastAdamW150_BS2x
):
    """Ablation: remove the curriculum. lambda(t) = 1 from epoch 0, no warmup,
    no ramp. Stochastic prior policy and reliability supervision still apply
    from the first iteration."""

    FAST_NAME = "nnUNetTrainerPriorAdaptV2NoCurr_FastAdamW150_BS2x"

    def _curriculum_warmup_epochs(self) -> int:  # noqa: D401
        return 0

    def _curriculum_ramp_epochs(self) -> int:  # noqa: D401
        return 0


class nnUNetTrainerPriorAdaptV2NoRel_FastAdamW150_BS2x(
    nnUNetTrainerPriorAdaptV2_FastAdamW150_BS2x
):
    """Ablation: drop the reliability auxiliary loss (set its weight to 0).
    The gates still receive a gradient signal from the segmentation loss
    through the residual update; only the explicit MSE-against-q term is removed."""

    FAST_NAME = "nnUNetTrainerPriorAdaptV2NoRel_FastAdamW150_BS2x"

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.reliability_loss_weight = 0.0


class nnUNetTrainerPriorAdaptV2NoPolicy_FastAdamW150_BS2x(
    nnUNetTrainerPriorAdaptV2_FastAdamW150_BS2x
):
    """Ablation: disable the stochastic prior policy. Every training sample
    receives a clean prior (no drop, no morphological corruption). The
    presence-mask gating and curriculum still apply."""

    FAST_NAME = "nnUNetTrainerPriorAdaptV2NoPolicy_FastAdamW150_BS2x"

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.prior_dropout_prob = 0.0
        self.prior_corruption_prob = 0.0
        self.prior_clean_prob = 1.0


# =============================================================================
# Input-concat + dense fusion (base of the GBM tuning-study "Concat" variant).
# The image encoder consumes (image + one-hot prior) as input channels; a
# separate prior encoder feeds the dense reliability-gated fusion at decoder
# stages 1 and 2. Same stochastic prior policy and curriculum as DRG.
# =============================================================================


from nnunetv2.training.nnUNetTrainer.variants.prioradapt.nnUNetTrainerPriorAdaptV2 import (
    nnUNetTrainerPriorAdaptV2Hybrid,
)


class nnUNetTrainerPriorAdaptV2Hybrid_FastAdamW150(
    _PriorAdaptFastAdamWMixin, nnUNetTrainerPriorAdaptV2Hybrid
):
    FAST_NAME = "nnUNetTrainerPriorAdaptV2Hybrid_FastAdamW150"
    FAST_NUM_EPOCHS = 150
    FAST_NUM_ITERATIONS_PER_EPOCH = 250
    FAST_NUM_VAL_ITERATIONS_PER_EPOCH = 20
    FAST_INITIAL_LR = 3e-4

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._apply_fast_adamw_budget()


import os
from pathlib import Path
from torch.nn import functional as F
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer as _VanillaTrainer


# =============================================================================
# GBM DRG tuning study (supplement): eight pre-specified single-axis variants
# of DRG, each targeting one cause of DRG's clean-prior gap to CC on GBM
# (D5 = GBM). Each is a small override of the matched DRG trainer.
# =============================================================================


class nnUNetTrainerPriorAdaptV2_D5Concat_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerPriorAdaptV2Hybrid_FastAdamW150,
):
    """Concat: image encoder takes (image + one-hot prior) channels; the
    dense-fusion prior pathway is kept."""
    FAST_NAME = "nnUNetTrainerPriorAdaptV2_D5Concat_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0


class nnUNetTrainerPriorAdaptV2_D5Wide_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerPriorAdaptV2_FastAdamW150,
):
    """Wide: full-width prior encoder (PRIOR_ENCODER_DENOMINATOR=1.0
    instead of 4.0). Quadruples prior pathway capacity."""
    FAST_NAME = "nnUNetTrainerPriorAdaptV2_D5Wide_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0
    PRIOR_ENCODER_DENOMINATOR: float = 1.0


class nnUNetTrainerPriorAdaptV2_D5MildPol_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerPriorAdaptV2_FastAdamW150,
):
    """MildPol: mild stochastic policy. drop=0.05, corrupt=0.10,
    clean=0.85."""
    FAST_NAME = "nnUNetTrainerPriorAdaptV2_D5MildPol_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0

    def __init__(self, plans, configuration, fold, dataset_json,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.prior_dropout_prob = 0.05
        self.prior_corruption_prob = 0.10
        self.prior_clean_prob = 0.85


class nnUNetTrainerPriorAdaptV2_D5Stage3_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerPriorAdaptV2_FastAdamW150,
):
    """Stage3: add dense fusion at decoder stage 3 (highest resolution).
    Per-voxel reliability gating now reaches the boundary-refinement layer."""
    FAST_NAME = "nnUNetTrainerPriorAdaptV2_D5Stage3_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0
    DENSE_STAGES = (1, 2, 3)


class nnUNetTrainerPriorAdaptV2_D5PathLR_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerPriorAdaptV2_FastAdamW150,
):
    """PathLR: per-pathway learning rate. Image-encoder params at the base
    LR (3e-4); prior-encoder + dense-fusion + global-attention params at 3x LR
    (9e-4). Lets the prior pathway catch up given its limited effective epochs."""
    FAST_NAME = "nnUNetTrainerPriorAdaptV2_D5PathLR_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0
    PRIOR_PATH_LR_MULT: float = 3.0

    def configure_optimizers(self):
        prior_keywords = ('prior_encoder', 'dense_fusions', 'global_attention',
                          'global_gate', 'global_token_pool')
        prior_params, image_params = [], []
        for n, p in self.network.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in n for k in prior_keywords):
                prior_params.append(p)
            else:
                image_params.append(p)
        groups = [
            {'params': image_params, 'lr': self.initial_lr},
            {'params': prior_params, 'lr': self.initial_lr * self.PRIOR_PATH_LR_MULT},
        ]
        optimizer = torch.optim.AdamW(groups, lr=self.initial_lr,
                                      weight_decay=self.weight_decay,
                                      betas=(0.9, 0.999), eps=1e-8)
        lr_scheduler = CosineAnnealingLR(optimizer, T_max=self.num_epochs,
                                         eta_min=self.FAST_ETA_MIN)
        self.print_to_log_file(
            f"D5PathLR: {len(image_params)} image params @ {self.initial_lr:g}, "
            f"{len(prior_params)} prior params @ {self.initial_lr * self.PRIOR_PATH_LR_MULT:g}",
            also_print_to_console=True)
        return optimizer, lr_scheduler


class nnUNetTrainerPriorAdaptV2_D5TwoPhase_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerPriorAdaptV2_FastAdamW150,
):
    """TwoPhase: two-phase training. Phase 1 (epochs 0-99): clean priors only
    (drop=0, corrupt=0, clean=1). Phase 2 (epochs 100-149): standard stochastic
    policy (drop=0.20, corrupt=0.30, clean=0.50). Inverse curriculum: learn to
    USE the prior first, then learn to be SKEPTICAL of it."""
    FAST_NAME = "nnUNetTrainerPriorAdaptV2_D5TwoPhase_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0
    PHASE_SWITCH_EPOCH: int = 100

    def __init__(self, plans, configuration, fold, dataset_json,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # Phase 1 starts here; on_train_epoch_start switches us to phase 2 at the right epoch.
        self.prior_dropout_prob = 0.0
        self.prior_corruption_prob = 0.0
        self.prior_clean_prob = 1.0
        self._twophase_switched = False

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        if not self._twophase_switched and self.current_epoch >= self.PHASE_SWITCH_EPOCH:
            self.prior_dropout_prob = 0.20
            self.prior_corruption_prob = 0.30
            self.prior_clean_prob = 0.50
            self._twophase_switched = True
            self.print_to_log_file(
                f"D5TwoPhase: switched to phase 2 at epoch {self.current_epoch} "
                f"(drop=0.20, corrupt=0.30, clean=0.50)",
                also_print_to_console=True)


class nnUNetTrainerPriorAdaptV2_D5Warm_FastAdamW150_BS2x(
    nnUNetTrainerPriorAdaptV2_D5Concat_FastAdamW150_BS2x,
):
    """Warm: warm-start the image encoder from the CC teacher
    (``nnUNetTrainer_FastAdamW150_BS2x`` on the same dataset and fold).
    Uses D5Concat (Hybrid input-concat) so the teacher and student share the same
    (1+K)-channel input layout, allowing direct encoder weight transfer including
    the first conv. Decoder, prior pathway, and dense fusion are random-init."""
    FAST_NAME = "nnUNetTrainerPriorAdaptV2_D5Warm_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0
    TEACHER_TRAINER_NAME: str = "nnUNetTrainer_FastAdamW150_BS2x"
    TEACHER_CHECKPOINT_NAME: str = "checkpoint_final.pth"

    def _resolve_teacher_path(self) -> Path:
        results_root = Path(os.environ["nnUNet_results"])
        ds_name = self.plans_manager.dataset_name
        plans_id = self.plans_manager.plans_name
        return (
            results_root
            / ds_name
            / f"{self.TEACHER_TRAINER_NAME}__{plans_id}__{self.configuration_name}"
            / f"fold_{self.fold}"
            / self.TEACHER_CHECKPOINT_NAME
        )

    def on_train_start(self):
        super().on_train_start()
        ckpt_path = self._resolve_teacher_path()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Warm-start teacher checkpoint not found at {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
        sd = ckpt.get("network_weights", ckpt.get("state_dict"))
        if sd is None:
            raise RuntimeError(f"No state dict found in {ckpt_path}")
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        # Hybrid: self.network is a _DenseGatedUNetHybrid wrapping main_backbone
        # (the image encoder + decoder) at .encoder/.decoder/etc. The teacher is a
        # standalone main_backbone with the same architecture, so its state dict
        # keys match the unwrapped backbone. Load by routing through the inner
        # main backbone module.
        target = self.network.module if hasattr(self.network, "module") else self.network
        # The Hybrid wrapper exposes `encoder` and `decoder` directly forwarded
        # to the inner main backbone components; load those subtrees.
        own = target.state_dict()
        loaded, skipped = 0, 0
        for k, v in sd.items():
            if k in own and own[k].shape == v.shape:
                own[k] = v
                loaded += 1
            else:
                skipped += 1
        target.load_state_dict(own)
        self.print_to_log_file(
            f"D5Warm: warm-started from teacher {ckpt_path} "
            f"({loaded} tensors loaded, {skipped} skipped due to shape/key mismatch)",
            also_print_to_console=True,
        )


class nnUNetTrainerPriorAdaptV2_D5KD_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerPriorAdaptV2_FastAdamW150,
):
    """KD: knowledge distillation from a frozen CC teacher (a plain
    ``nnUNetTrainer_FastAdamW150_BS2x`` model trained on the same dataset and fold
    with the prior packed as input channels). The KD loss is the per-voxel KL
    divergence between the teacher's and the student's softmax, applied only on a
    clean-prior pass, so the teacher's behaviour on corrupted priors is not
    distilled. The prior encoder keeps the standard C/4 width.

    Schedule: the KD weight ramps from 0 to KD_WEIGHT_MAX over the same warmup +
    ramp curriculum used for the local conditioning scale.
    """

    FAST_NAME = "nnUNetTrainerPriorAdaptV2_D5KD_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0
    PRIOR_ENCODER_DENOMINATOR: float = 4.0

    KD_WEIGHT_MAX: float = 0.5
    TEACHER_TRAINER_NAME: str = "nnUNetTrainer_FastAdamW150_BS2x"
    TEACHER_CHECKPOINT_NAME: str = "checkpoint_final.pth"

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.teacher: nn.Module | None = None

    def on_train_start(self):
        super().on_train_start()
        if self.teacher is None:
            self._init_teacher()

    def _resolve_teacher_path(self) -> Path:
        results_root = Path(os.environ["nnUNet_results"])
        ds_name = self.plans_manager.dataset_name
        plans_id = self.plans_manager.plans_name
        return (
            results_root
            / ds_name
            / f"{self.TEACHER_TRAINER_NAME}__{plans_id}__{self.configuration_name}"
            / f"fold_{self.fold}"
            / self.TEACHER_CHECKPOINT_NAME
        )

    def _init_teacher(self):
        ckpt_path = self._resolve_teacher_path()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Teacher checkpoint not found at {ckpt_path}")
        teacher_net = _VanillaTrainer.build_network_architecture(
            self.plans_manager,
            self.configuration_manager,
            self.num_input_channels,
            self.label_manager.num_segmentation_heads,
            enable_deep_supervision=True,
        )
        ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
        sd = ckpt.get("network_weights", ckpt.get("state_dict"))
        if sd is None:
            raise RuntimeError(f"No state dict found in {ckpt_path}")
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        teacher_net.load_state_dict(sd)
        teacher_net.to(self.device)
        teacher_net.eval()
        for p in teacher_net.parameters():
            p.requires_grad_(False)
        # Disable DS so forward returns just the highest-res output.
        if hasattr(teacher_net, "decoder") and hasattr(teacher_net.decoder, "deep_supervision"):
            teacher_net.decoder.deep_supervision = False
        self.teacher = teacher_net
        self.print_to_log_file(
            f"KD: loaded CC teacher from {ckpt_path}",
            also_print_to_console=True,
        )

    def _build_clean_prior_batch(self, raw_data: torch.Tensor) -> torch.Tensor:
        """Force the prior channels (>= 1) to their clean binary form."""
        if raw_data.shape[1] <= 1:
            return raw_data
        clean = raw_data.clone()
        clean[:, 1:] = (clean[:, 1:] > 0.5).to(dtype=clean.dtype)
        return clean

    def _kd_weight(self) -> float:
        """KD weight follows the local-conditioning curriculum:
        0 during warmup, ramps 0 -> KD_WEIGHT_MAX during ramp, KD_WEIGHT_MAX after."""
        return self.KD_WEIGHT_MAX * self._local_conditioning_scale()

    def train_step(self, batch: dict) -> dict:
        reliability_loss_active = self._reliability_loss_active()
        kd_weight = self._kd_weight() if (reliability_loss_active and self.teacher is not None) else 0.0

        # Pass A: standard stochastic-policy degradation.
        data_a, reliability_target = self._apply_prior_conditioning(
            batch["data"],
            batch["target"],
            compute_reliability_targets=reliability_loss_active,
        )
        target = batch["target"]

        data_a = data_a.to(self.device, non_blocking=True)
        target = self._move_target_to_device(target)
        if reliability_target is not None:
            reliability_target = reliability_target.to(self.device, non_blocking=True)

        kd_active = (kd_weight > 0.0) and (data_a.shape[1] > 1)
        if kd_active:
            data_b = self._build_clean_prior_batch(batch["data"]).to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output_a = self.network(data_a, return_aux=reliability_loss_active)
            if reliability_loss_active:
                seg_a, aux = output_a
            else:
                seg_a, aux = output_a, None
            seg_loss_a = self.loss(seg_a, target)
            if reliability_loss_active:
                rel_loss = self._compute_reliability_loss(aux["gate_maps"], reliability_target)
            else:
                rel_loss = seg_loss_a.new_zeros(())

            if kd_active:
                # Student forward on clean batch (no aux needed).
                student_seg_b = self.network(data_b, return_aux=False)
                if isinstance(student_seg_b, list):
                    student_seg_b = student_seg_b[0]
                # Teacher forward (frozen, no grad). Teacher returns a single tensor
                # because we disabled DS at load time.
                with torch.no_grad():
                    teacher_seg_b = self.teacher(data_b)
                    if isinstance(teacher_seg_b, list):
                        teacher_seg_b = teacher_seg_b[0]
                # KL(teacher || student) per voxel, averaged over batch and spatial.
                t_logsoft = F.log_softmax(teacher_seg_b, dim=1)
                t_softmax = t_logsoft.exp()
                s_logsoft = F.log_softmax(student_seg_b, dim=1)
                kd_loss = (t_softmax * (t_logsoft - s_logsoft)).sum(dim=1).mean()
            else:
                kd_loss = seg_loss_a.new_zeros(())

            total_loss = (
                seg_loss_a
                + self.reliability_loss_weight * rel_loss
                + kd_weight * kd_loss
            )

        self._optimizer_step(total_loss)
        return {
            "loss": total_loss.detach().cpu().numpy(),
            "seg_loss": seg_loss_a.detach().cpu().numpy(),
            "rel_loss": rel_loss.detach().cpu().numpy(),
            "kd_loss": kd_loss.detach().cpu().numpy(),
        }
