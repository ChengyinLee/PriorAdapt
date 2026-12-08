"""PriorAdapt-DRG trainer.

Uses the shared training loop and reliability loss of
``PriorConditionedTrainerBase`` and builds a ``DenseGatedUNet``: stage-0 gated
cross-attention plus dense per-voxel reliability-gated residual fusion at
decoder stages 1 and 2.
"""

from __future__ import annotations

import torch
from torch import autocast, nn

from nnunetv2.training.nnUNetTrainer.variants.prioradapt.common import (
    build_main_backbone,
    build_prior_encoder,
    resolve_arch_init_kwargs,
)
from nnunetv2.training.nnUNetTrainer.variants.prioradapt.dense_gated_unet import DenseGatedUNet
from nnunetv2.training.nnUNetTrainer.variants.prioradapt.prior_conditioned_trainers import (
    PriorConditionedTrainerBase,
)
from nnunetv2.utilities.helpers import dummy_context
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager


class nnUNetTrainerPriorAdaptV2(PriorConditionedTrainerBase):
    DENSE_STAGES = (1, 2)
    PRIOR_ENCODER_DENOMINATOR: float = 4.0  # prior encoder uses C/4 channel width by default

    @staticmethod
    def _build_dense_gated_unet(
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool,
        dense_stages: tuple[int, ...],
        prior_encoder_denominator: float = 4.0,
    ) -> nn.Module:
        if num_input_channels <= 1:
            raise RuntimeError("nnUNetTrainerPriorAdaptV2 expects at least one prior channel")

        main_backbone = build_main_backbone(configuration_manager, 1, num_output_channels, enable_deep_supervision)
        resolved_arch_kwargs = resolve_arch_init_kwargs(
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
        )
        prior_encoder = build_prior_encoder(
            configuration_manager.network_arch_class_name,
            resolved_arch_kwargs,
            input_channels=num_input_channels - 1,
            feature_denominator=prior_encoder_denominator,
        )
        return DenseGatedUNet(main_backbone, prior_encoder, dense_stages=dense_stages)

    @classmethod
    def build_network_architecture(
        cls,
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        return cls._build_dense_gated_unet(
            configuration_manager,
            num_input_channels,
            num_output_channels,
            enable_deep_supervision,
            cls.DENSE_STAGES,
            prior_encoder_denominator=cls.PRIOR_ENCODER_DENOMINATOR,
        )

    def train_step(self, batch: dict) -> dict:
        reliability_loss_active = self._reliability_loss_active()
        data, reliability_target = self._apply_prior_conditioning(
            batch["data"],
            batch["target"],
            compute_reliability_targets=reliability_loss_active,
        )
        target = batch["target"]

        data = data.to(self.device, non_blocking=True)
        target = self._move_target_to_device(target)
        if reliability_target is not None:
            reliability_target = reliability_target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            network_output = self.network(data, return_aux=reliability_loss_active)
            if reliability_loss_active:
                segmentation_output, aux = network_output
            else:
                segmentation_output, aux = network_output, None
            segmentation_loss = self.loss(segmentation_output, target)
            if reliability_loss_active:
                reliability_loss = self._compute_reliability_loss(aux["gate_maps"], reliability_target)
            else:
                reliability_loss = segmentation_loss.new_zeros(())
            total_loss = segmentation_loss + self.reliability_loss_weight * reliability_loss

        self._optimizer_step(total_loss)
        return {
            "loss": total_loss.detach().cpu().numpy(),
            "seg_loss": segmentation_loss.detach().cpu().numpy(),
            "rel_loss": reliability_loss.detach().cpu().numpy(),
        }


class nnUNetTrainerPriorAdaptV2Hybrid(nnUNetTrainerPriorAdaptV2):
    """Hybrid: image encoder consumes (image + one-hot prior) as input channels
    (like naive concat) AND a separate prior encoder feeds the dense
    reliability-gated fusion at decoder stages 1 and 2 (like PriorAdapt-DRG).

    Hypothesis: the input-concatenated path captures the easy clean-prior
    signal that nnU-Net's default trainer extracts effectively when test
    priors are clean, while the dense fusion path provides per-voxel
    reliability gating that prevents the safety-floor collapse under prior
    corruption. The two pathways are trained jointly under the same
    stochastic prior policy used by DRG, so the input-concat path also sees
    drop/corrupt/clean training samples and cannot overfit to clean priors.

    The safe-init reduction is approximate rather than bit-equivalent here:
    when the prior is absent (m = 0) we zero the prior input channels of the
    image encoder, but the image-encoder biases on those channels still emit
    a learned constant. The corruption sweep tests the realized safety floor
    empirically.
    """

    DENSE_STAGES = (1, 2)

    @staticmethod
    def _build_dense_gated_unet(
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool,
        dense_stages: tuple[int, ...],
        prior_encoder_denominator: float = 4.0,
    ) -> nn.Module:
        if num_input_channels <= 1:
            raise RuntimeError("nnUNetTrainerPriorAdaptV2Hybrid expects at least one prior channel")

        # Image encoder takes (image + K prior channels); the prior encoder takes the K
        # prior channels alone for the dense fusion pathway.
        main_backbone = build_main_backbone(
            configuration_manager, num_input_channels, num_output_channels, enable_deep_supervision
        )
        resolved_arch_kwargs = resolve_arch_init_kwargs(
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
        )
        prior_encoder = build_prior_encoder(
            configuration_manager.network_arch_class_name,
            resolved_arch_kwargs,
            input_channels=num_input_channels - 1,
            feature_denominator=prior_encoder_denominator,
        )
        from nnunetv2.training.nnUNetTrainer.variants.prioradapt.dense_gated_unet import (
            DenseGatedUNet,
        )

        return _DenseGatedUNetHybrid(main_backbone, prior_encoder, dense_stages=dense_stages)


# Local import-style wrapper to avoid touching dense_gated_unet.py directly: we subclass
# DenseGatedUNet and override only forward() to feed the full (image + prior) tensor into
# the main encoder while keeping the prior pathway separate.
from nnunetv2.training.nnUNetTrainer.variants.prioradapt.dense_gated_unet import DenseGatedUNet
from nnunetv2.training.nnUNetTrainer.variants.prioradapt.common import prior_presence_mask


class _DenseGatedUNetHybrid(DenseGatedUNet):
    """Same as DenseGatedUNet, but the main image encoder consumes
    (image + one-hot prior) directly instead of the image alone. The prior
    pathway is unchanged. Presence-mask gating still applies to all dense
    fusion sites and to the prior encoder features.
    """

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        image = x[:, :1]
        prior = x[:, 1:]
        prior_presence = prior_presence_mask(prior).to(dtype=image.dtype)

        # Image encoder consumes (image + prior * m). When m = 0 the prior input is
        # zeroed; the encoder biases still emit a learned constant on those channels,
        # so the safe-init reduction is approximate rather than bit-equivalent.
        encoder_input = torch.cat((image, prior * prior_presence), dim=1)
        main_skips = self.encoder(encoder_input)

        # Prior encoder pathway is unchanged: takes the (un-presence-masked) prior so
        # the gate can predict reliability from the same input the image encoder sees,
        # but the resulting prior features are presence-masked downstream.
        prior_skips = [feature_map * prior_presence for feature_map in self.prior_encoder(prior)]

        lres_input = main_skips[-1]
        seg_outputs: list[torch.Tensor] = []
        gate_outputs: list[torch.Tensor] = []

        for stage_idx in range(len(self.decoder.stages)):
            current = self.decoder.transpconvs[stage_idx](lres_input)
            current = torch.cat((current, main_skips[-(stage_idx + 2)]), dim=1)
            current = self.decoder.stages[stage_idx](current)

            if stage_idx == 0:
                tokens = self.global_token_pool(prior_skips[-1])
                gate = self.global_gate(current, tokens) * prior_presence
                current = self.global_attention(current, tokens, gate, scale=1.0)
                gate_outputs.append(gate)
            elif stage_idx in self.dense_stages:
                prior_feat = prior_skips[-(stage_idx + 2)]
                fusion = self.dense_fusions[str(stage_idx)]
                current, gate = fusion(
                    current,
                    prior_feat,
                    prior_presence=prior_presence,
                    scale=self.local_conditioning_scale,
                )
                gate_outputs.append(gate)

            if self.decoder.deep_supervision:
                seg_outputs.append(self.decoder.seg_layers[stage_idx](current))
            elif stage_idx == (len(self.decoder.stages) - 1):
                seg_outputs.append(self.decoder.seg_layers[-1](current))
            lres_input = current

        seg_outputs = seg_outputs[::-1]
        result = seg_outputs if self.decoder.deep_supervision else seg_outputs[0]
        if return_aux:
            return result, {"gate_maps": gate_outputs}
        return result
