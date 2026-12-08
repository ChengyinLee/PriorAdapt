"""Matched-training-distribution variants of the external baselines.

Supplement, "Matched-Policy Retraining of External Baselines": HeMIS / mmFormer / RFNet are trained under
their native *binary* prior policy (drop 0.5 / clean 0.5, no morphological corruption),
then scored on shift/dilation/erosion cells they never saw during training. These
subclasses retrain each baseline under the SAME stochastic morphological policy used by
PriorAdapt-DRG (drop 0.2 / corrupt 0.3 / clean 0.5). The corruption logic itself lives in
PriorConditionedTrainerBase and is gated only on ``prior_corruption_prob``, so overriding
the three probabilities is sufficient and changes nothing else about the architecture.
"""

import torch

from nnunetv2.training.nnUNetTrainer.variants.baselines.nnUNetTrainerHeMIS import (
    nnUNetTrainerHeMIS_FastAdamW150_BS2x,
)
from nnunetv2.training.nnUNetTrainer.variants.baselines.nnUNetTrainerMMFormer import (
    nnUNetTrainerMMFormer_FastAdamW150_BS2x,
)
from nnunetv2.training.nnUNetTrainer.variants.baselines.nnUNetTrainerRFNet import (
    nnUNetTrainerRFNet_FastAdamW150_BS2x,
)

_STOCH = dict(prior_dropout_prob=0.2, prior_corruption_prob=0.3, prior_clean_prob=0.5)


class nnUNetTrainerHeMISStoch_FastAdamW150_BS2x(nnUNetTrainerHeMIS_FastAdamW150_BS2x):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.prior_dropout_prob = _STOCH["prior_dropout_prob"]
        self.prior_corruption_prob = _STOCH["prior_corruption_prob"]
        self.prior_clean_prob = _STOCH["prior_clean_prob"]


class nnUNetTrainerMMFormerStoch_FastAdamW150_BS2x(nnUNetTrainerMMFormer_FastAdamW150_BS2x):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.prior_dropout_prob = _STOCH["prior_dropout_prob"]
        self.prior_corruption_prob = _STOCH["prior_corruption_prob"]
        self.prior_clean_prob = _STOCH["prior_clean_prob"]


class nnUNetTrainerRFNetStoch_FastAdamW150_BS2x(nnUNetTrainerRFNet_FastAdamW150_BS2x):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.prior_dropout_prob = _STOCH["prior_dropout_prob"]
        self.prior_corruption_prob = _STOCH["prior_corruption_prob"]
        self.prior_clean_prob = _STOCH["prior_clean_prob"]
