"""PriorAdapt-BDE: bottleneck dual-encoder fusion with a presence switch."""

from __future__ import annotations

import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.prioradapt.common import (
    build_main_backbone,
    build_prior_encoder,
    resolve_arch_init_kwargs,
)
from nnunetv2.training.nnUNetTrainer.variants.prioradapt.prior_conditioned_trainers import PriorConditionedTrainerBase
from nnunetv2.training.nnUNetTrainer.variants.prioradapt.prior_conditioned_unet import PriorConditionedUNet
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager


class nnUNetTrainerDualEncoder(PriorConditionedTrainerBase):
    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        if num_input_channels <= 1:
            raise RuntimeError("nnUNetTrainerDualEncoder expects at least one prior channel")

        main_backbone = build_main_backbone(configuration_manager, 1, num_output_channels, enable_deep_supervision)
        resolved_arch_kwargs = resolve_arch_init_kwargs(
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
        )
        prior_encoder = build_prior_encoder(
            configuration_manager.network_arch_class_name,
            resolved_arch_kwargs,
            input_channels=num_input_channels - 1,
        )
        return PriorConditionedUNet(main_backbone, prior_encoder)
