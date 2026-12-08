"""PriorAdapt-CC trained with the BDE/DRG stochastic prior policy
(supplement, "CC + Stochastic Policy Ablation").

Purpose: separate architectural and training-distribution effects in the
robustness sweep. In the main tables CC is trained with clean priors and BDE/DRG
with the stochastic policy; this control applies the same drop/corrupt/clean policy to the CC architecture (image
encoder consumes [image; one-hot prior] channels directly; no separate prior
encoder, no presence handling, no gates).

The architecture is the unmodified nnU-Net v2 backbone built by the parent
class — the only change is the prior conditioning applied in the training step.
The reliability auxiliary loss is not used (CC has no gates).
"""
from __future__ import annotations

import torch
from torch import autocast

from nnunetv2.training.nnUNetTrainer.variants.prioradapt.nnUNetTrainerPriorAdaptFastBudget import (
    _PriorAdaptFastAdamWMixin,
    _PriorAdaptV2BatchSizeMultiplierMixin,
)
from nnunetv2.training.nnUNetTrainer.variants.prioradapt.prior_conditioned_trainers import (
    PriorConditionedTrainerBase,
)
from nnunetv2.utilities.helpers import dummy_context


class nnUNetTrainerCCStochPol(PriorConditionedTrainerBase):
    """CC architecture (default nnU-Net v2 backbone) + stochastic prior policy.

    Inherits PriorConditionedTrainerBase only for the policy and to override
    `train_step` so the reliability auxiliary loss is not computed.
    `build_network_architecture` is the inherited nnU-Net v2 default, which
    constructs the standard backbone for the dataset's full input-channel count
    (image + K prior channels for the *PriorOneHot dataset variants). No prior
    encoder, no fusion module, no gates.
    """

    def train_step(self, batch: dict) -> dict:
        # Apply the stochastic policy to the prior channels; do NOT compute
        # reliability targets (CC has no gates to supervise).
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


class nnUNetTrainerCCStochPol_FastAdamW150(
    _PriorAdaptFastAdamWMixin,
    nnUNetTrainerCCStochPol,
):
    FAST_NAME = "nnUNetTrainerCCStochPol_FastAdamW150"
    FAST_NUM_EPOCHS = 150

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


class nnUNetTrainerCCStochPol_FastAdamW150_BS2x(
    _PriorAdaptV2BatchSizeMultiplierMixin,
    nnUNetTrainerCCStochPol_FastAdamW150,
):
    FAST_NAME = "nnUNetTrainerCCStochPol_FastAdamW150_BS2x"
    BATCH_SIZE_MULTIPLIER = 2.0
