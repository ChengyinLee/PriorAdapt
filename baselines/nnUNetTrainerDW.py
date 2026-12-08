"""nnU-Net trainer for the DW-Adapter baseline.

Architecture: ``DWAdapter`` (two-encoder UNet + canonical Rokuss et al.
Difference Weighting block at every skip resolution; see ``dw_adapter.py``).

Training distribution: matched fast-BS2x schedule with the same drop/corrupt/
clean stochastic prior policy used by BDE and DRG (drop 0.2 / corrupt 0.3 /
clean 0.5). This isolates the fusion mechanism from the training distribution
when comparing against PriorAdapt-DRG and RFNet.

Schedule: matched fast-BS2x (AdamW lr 3e-4, weight decay 1e-4, cosine to 1e-6,
150 epochs, 250/20 train/val iters per epoch, batch size doubled).
"""
from __future__ import annotations

import torch
from torch import autocast, nn

from nnunetv2.training.nnUNetTrainer.variants.baselines.dw_adapter import DWAdapter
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


class nnUNetTrainerDW(PriorConditionedTrainerBase):
    """DW-Adapter baseline trainer (matched fast-BS2x + stochastic policy)."""

    PRIOR_ENCODER_DENOMINATOR: float = 4.0  # ~C/4 prior encoder, matches BDE/DRG/RFNet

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
            raise RuntimeError("nnUNetTrainerDW expects at least one prior channel")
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
        return DWAdapter(main_backbone, prior_encoder)

    def train_step(self, batch: dict) -> dict:
        # Apply the stochastic policy to the prior channels; no reliability
        # auxiliary loss for the DW baseline (it has no learned gates).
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


class nnUNetTrainerDW_FastAdamW150(_PriorAdaptFastAdamWMixin, nnUNetTrainerDW):
    FAST_NAME = "nnUNetTrainerDW_FastAdamW150"
    FAST_NUM_EPOCHS = 150

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._apply_fast_adamw_budget()


class nnUNetTrainerDW_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerDW_FastAdamW150,
):
    FAST_NAME = "nnUNetTrainerDW_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0
