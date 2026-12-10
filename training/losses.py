"""Loss used to train the original TransitNet classifier."""

from __future__ import annotations

import torch.nn as nn


def binary_logits_loss() -> nn.BCEWithLogitsLoss:
    """Mean binary cross-entropy on a single logit.

    Targets are float labels in ``{0, 1}`` with shape ``(batch, 1)``.
    The loss is computed on the raw logit. The decision threshold of 0.5 is
    applied to ``sigmoid(logit)`` only at evaluation time.
    """
    return nn.BCEWithLogitsLoss(reduction="mean")
