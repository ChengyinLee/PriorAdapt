"""PriorAdapt-CC augmented with a trivial per-volume presence channel
(supplement, "CC with a Trivial Presence Channel").

BDE's main mechanism beyond input concatenation is its presence-mask
switch m, which selects the image-only branch when the prior is absent. This
trainer tests whether that advantage survives against the *cheapest possible*
presence signal: append a single extra input channel that is a per-volume
constant equal to the presence indicator m (1 if the prior is present anywhere
in the patch, 0 if absent/dropped), and otherwise train the unmodified CC
architecture. If CC+presence closes the CC->BDE gap, the benefit is the
present/absent bit rather than BDE's learned bottleneck switch; if it does not,
BDE's architectural switch is doing more than a trivial channel.

Implementation: the presence channel is derived *inside* the network wrapper
from the prior channels of the input, so it is computed identically during
training, validation, and sliding-window inference (build_network_architecture
is shared across all three). Training uses the same drop/corrupt/clean policy as
BDE/DRG so that m actually varies during training (a presence channel trained on
always-clean priors would be a constant 1 and carry no signal). No prior
encoder, no fusion module, no gates, no reliability loss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import autocast

from nnunetv2.training.nnUNetTrainer.variants.prioradapt.nnUNetTrainerPriorAdaptFastBudget import (
    _PriorAdaptFastAdamWMixin,
    _PriorAdaptV2BatchSizeMultiplierMixin,
)
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.prioradapt.prior_conditioned_trainers import (
    PriorConditionedTrainerBase,
)
from nnunetv2.utilities.helpers import dummy_context


class _PresenceChannelWrapper(nn.Module):
    """Append a per-volume presence channel derived from the prior channels.

    Input ``x`` is ``[image (1 ch); one-hot prior (K ch)]``. We compute a scalar
    presence indicator per sample, ``m = 1`` iff any prior voxel is non-zero in
    the patch, broadcast it to a full spatial channel, concatenate it, and hand
    the ``C+1``-channel tensor to the wrapped nnU-Net. The wrapped network was
    built for ``C+1`` input channels. Output (a tensor or a deep-supervision
    list) is passed through unchanged.
    """

    def __init__(self, inner: nn.Module, num_image_channels: int = 1):
        super().__init__()
        self.inner = inner
        self.num_image_channels = num_image_channels

    def __getattr__(self, name):
        # Delegate attributes nnU-Net expects on the network (e.g. `decoder`,
        # `encoder` for set_deep_supervision_enabled) to the wrapped module.
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def forward(self, x: torch.Tensor):
        prior = x[:, self.num_image_channels:]
        # per-sample presence: any prior voxel present anywhere in the patch
        present = (prior.abs().flatten(1).sum(dim=1) > 0).to(x.dtype)  # [B]
        shape = [x.shape[0], 1] + [1] * (x.ndim - 2)
        presence_channel = present.view(*shape).expand(x.shape[0], 1, *x.shape[2:])
        return self.inner(torch.cat([x, presence_channel], dim=1))


class nnUNetTrainerCCPresence(PriorConditionedTrainerBase):
    """CC backbone + one trivial per-volume presence channel + stochastic policy."""

    @staticmethod
    def build_network_architecture(plans_manager,
                                   configuration_manager,
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        # Build the standard nnU-Net backbone for one EXTRA input channel (the
        # presence channel), then wrap it so that channel is synthesized from the
        # prior at train/val/inference time. The caller passes the dataset's real
        # input-channel count (image + K prior); the wrapper adds the +1.
        inner = nnUNetTrainer.build_network_architecture(
            plans_manager,
            configuration_manager,
            num_input_channels + 1,
            num_output_channels,
            enable_deep_supervision,
        )
        return _PresenceChannelWrapper(inner, num_image_channels=1)

    def train_step(self, batch: dict) -> dict:
        # Same stochastic prior policy as BDE/DRG; no reliability targets (no gates).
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


class nnUNetTrainerCCPresence_FastAdamW150(
    _PriorAdaptFastAdamWMixin,
    nnUNetTrainerCCPresence,
):
    FAST_NAME = "nnUNetTrainerCCPresence_FastAdamW150"
    FAST_NUM_EPOCHS = 150

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._apply_fast_adamw_budget()


class nnUNetTrainerCCPresence_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerCCPresence_FastAdamW150,
):
    FAST_NAME = "nnUNetTrainerCCPresence_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0
