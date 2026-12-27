# SPDX-License-Identifier: BSD-3-Clause
"""Losses."""

from ... import _C
from .module import Module
from ... import Tensor
from .distance import PairwiseDistance
from ..._C._modules import CosineEmbeddingLoss, MarginRankingLoss, TripletMarginLoss, GaussianNLLLoss
from ..._C._modules import BCELoss, MultiLabelSoftMarginLoss, HuberLoss, SmoothL1Loss, SoftMarginLoss, HingeEmbeddingLoss, PoissonNLLLoss, KLDivLoss
from .distance import PairwiseDistance
from ..._C._modules import CosineEmbeddingLoss, MarginRankingLoss, TripletMarginLoss, GaussianNLLLoss
from ..._C._modules import BCEWithLogitsLoss, CrossEntropyLoss, L1Loss, MSELoss, NLLLoss, _Loss, _WeightedLoss


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
