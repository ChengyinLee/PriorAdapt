"""nnU-Net trainer for the mmFormer-style baseline.

Architecture: ``MMFormerAdapter`` (two encoders + intra-modal transformer per
modality + presence-masked inter-modal transformer at the bottleneck). See
``mmformer_adapter.py`` for the adaptation rationale.

Training distribution: mmFormer was designed for binary-subset missing modality;
we therefore use the same binary policy as HeMIS / RFNet (drop 0.5 / clean 0.5,
no morphological corruption). This trains the model at its design point and
keeps the inference corruption sweep (absence / shift / dilation / erosion /
dropout) out-of-distribution for the morphological cells, mirroring how RFNet
is treated in the main results.

Schedule: matched fast-BS2x (AdamW lr 3e-4, weight decay 1e-4, cosine to 1e-6,
150 epochs, 250/20 train/val iters per epoch, batch size doubled).
"""
from __future__ import annotations

import torch
from torch import autocast, nn

from nnunetv2.training.nnUNetTrainer.variants.baselines.mmformer_adapter import MMFormerAdapter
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
from nnunetv2.utilities.plans_handling.plans_handler import (
    ConfigurationManager,
    PlansManager,
)


class nnUNetTrainerMMFormer(PriorConditionedTrainerBase):
    """mmFormer-style baseline trainer (matched fast-BS2x + binary policy)."""

    PRIOR_ENCODER_DENOMINATOR: float = 4.0  # ~C/4 prior encoder, matches BDE/DRG/RFNet/DW/HeMIS
    MMFORMER_EMBED_DIM: int = 256
    MMFORMER_NUM_HEADS: int = 4
    MMFORMER_INTRA_DEPTH: int = 1
    MMFORMER_INTER_DEPTH: int = 1

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # mmFormer-style binary missing-modality policy.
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
            raise RuntimeError("nnUNetTrainerMMFormer expects at least one prior channel")
        main_backbone = build_main_backbone(
            configuration_manager, 1, num_output_channels, enable_deep_supervision
        )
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
        return MMFormerAdapter(
            main_backbone,
            prior_encoder,
            embed_dim=cls.MMFORMER_EMBED_DIM,
            num_heads=cls.MMFORMER_NUM_HEADS,
            intra_depth=cls.MMFORMER_INTRA_DEPTH,
            inter_depth=cls.MMFORMER_INTER_DEPTH,
        )

    def train_step(self, batch: dict) -> dict:
        data, _ = self._apply_prior_conditioning(
            batch["data"], batch["target"], compute_reliability_targets=False,
        )
        target = batch["target"]
        data = data.to(self.device, non_blocking=True)
        target = self._move_target_to_device(target)
        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output = self.network(data)
            loss = self.loss(output, target)
        self._optimizer_step(loss)
        return {"loss": loss.detach().cpu().numpy()}


class nnUNetTrainerMMFormer_FastAdamW150(
    _PriorAdaptFastAdamWMixin,
    nnUNetTrainerMMFormer,
):
    FAST_NAME = "nnUNetTrainerMMFormer_FastAdamW150"
    FAST_NUM_EPOCHS = 150

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._apply_fast_adamw_budget()


class nnUNetTrainerMMFormer_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerMMFormer_FastAdamW150,
):
    FAST_NAME = "nnUNetTrainerMMFormer_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0
