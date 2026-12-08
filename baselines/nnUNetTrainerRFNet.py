"""nnU-Net trainer for the RFNet-style baseline.

Architecture: ``RFNetAdapter`` (two encoders + region-aware fusion at the
bottleneck + auxiliary reconstruction head). See ``rfnet_adapter.py`` for the
adaptation rationale.

Training distribution: matches RFNet's binary-modality design — drop the prior
with probability 0.5 and present-clean with probability 0.5. We do *not* apply
the dilation/erosion/translation corruption used by BDE/DRG, because RFNet was
designed for binary modality presence and the comparison is most informative
when each method is trained at its design point. The corruption sweep at
inference exposes the difference: PriorAdapt-DRG sees corrupted priors during
training; RFNet does not.

Schedule: matched fast-BS2x (AdamW lr 3e-4, weight decay 1e-4, cosine to 1e-6,
150 epochs, 250/20 train/val iters per epoch, batch size doubled).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import autocast, nn

from nnunetv2.training.nnUNetTrainer.variants.baselines.rfnet_adapter import RFNetAdapter
from nnunetv2.training.nnUNetTrainer.variants.prioradapt.common import (
    build_main_backbone,
    build_prior_encoder,
    resolve_arch_init_kwargs,
)
from nnunetv2.training.nnUNetTrainer.variants.prioradapt.nnUNetTrainerPriorAdaptFastBudget import (
    _PriorAdaptFastAdamWMixin,
    _PriorAdaptV2BatchSizeMultiplierMixin,
)
from nnunetv2.training.nnUNetTrainer.variants.prioradapt.prior_conditioned_trainers import (
    PriorConditionedTrainerBase,
)
from nnunetv2.utilities.helpers import dummy_context
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager


class nnUNetTrainerRFNet(PriorConditionedTrainerBase):
    """RFNet-style baseline for the robustness comparison.

    Inherits PriorConditionedTrainerBase to reuse the prior-conditioning
    plumbing (``_apply_prior_conditioning``) and the warmup-only ``m=0``
    override; overrides the policy probabilities to be binary
    (drop=0.5, corrupt=0.0, clean=0.5) consistent with RFNet's design.
    """

    RECON_LOSS_WEIGHT = 0.1
    PRIOR_ENCODER_DENOMINATOR: float = 4.0  # ~C/4 width prior encoder, matches BDE/DRG

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # Override policy: RFNet-style binary modality presence only.
        self.prior_dropout_prob = 0.5
        self.prior_corruption_prob = 0.0
        self.prior_clean_prob = 0.5

    @classmethod
    def build_network_architecture(
        cls,
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        if num_input_channels <= 1:
            raise RuntimeError("nnUNetTrainerRFNet expects at least one prior channel")
        main_backbone = build_main_backbone(configuration_manager, 1, num_output_channels, enable_deep_supervision)
        resolved = resolve_arch_init_kwargs(
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
        )
        prior_encoder = build_prior_encoder(
            configuration_manager.network_arch_class_name,
            resolved,
            input_channels=num_input_channels - 1,
            feature_denominator=cls.PRIOR_ENCODER_DENOMINATOR,
        )
        return RFNetAdapter(main_backbone, prior_encoder)

    def _compute_recon_loss(self, aux: dict) -> torch.Tensor:
        recon_pred = aux["recon_pred"]
        recon_target = aux["recon_target"]
        presence = aux["presence"]  # [B, 1, 1, 1, 1]
        # Mask out absent-prior samples; they have no defined target.
        per_sample_mse = F.mse_loss(recon_pred, recon_target, reduction="none").mean(dim=(1, 2, 3, 4))
        weights = presence.view(-1)
        denom = weights.sum().clamp(min=1.0)
        return (per_sample_mse * weights).sum() / denom

    def train_step(self, batch: dict) -> dict:
        data, _ = self._apply_prior_conditioning(
            batch["data"], batch["target"], compute_reliability_targets=False,
        )
        target = batch["target"]
        data = data.to(self.device, non_blocking=True)
        target = self._move_target_to_device(target)
        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output, aux = self.network(data, return_aux=True)
            seg_loss = self.loss(output, target)
            recon_loss = self._compute_recon_loss(aux)
            total_loss = seg_loss + self.RECON_LOSS_WEIGHT * recon_loss
        self._optimizer_step(total_loss)
        return {
            "loss": total_loss.detach().cpu().numpy(),
            "seg_loss": seg_loss.detach().cpu().numpy(),
            "recon_loss": recon_loss.detach().cpu().numpy(),
        }


class nnUNetTrainerRFNet_FastAdamW150(
    _PriorAdaptFastAdamWMixin,
    nnUNetTrainerRFNet,
):
    FAST_NAME = "nnUNetTrainerRFNet_FastAdamW150"
    FAST_NUM_EPOCHS = 150

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._apply_fast_adamw_budget()


class nnUNetTrainerRFNet_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerRFNet_FastAdamW150,
):
    FAST_NAME = "nnUNetTrainerRFNet_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0
