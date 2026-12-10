"""Multi-head self-attention block used by TransitNet.

The original model projects the convolutional feature map to a width of 16
and runs 8 attention heads. Parameter names match the research checkpoints.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import init


class MultiHeadAttention(nn.Module):
    """1D multi-head self-attention with an optional channel projection.

    Input shape is ``(batch, channels, length)``. The output sequence is
    ``(batch, length, embed_dim)``.

    When ``att_channels`` is not 256, pointwise convolutions map the incoming
    channels onto the attention width. The original setting uses
    ``att_channels=16``, so that projection is active. ``att_channels`` must
    be divisible by ``num_heads``.
    """

    @staticmethod
    def weight_init(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            init.uniform_(module.weight, -0.05, 0.05)
            if module.bias is not None:
                init.zeros_(module.bias)

    def __init__(
        self,
        in_channels: int = 256,
        att_channels: int = 16,
        num_heads: int = 8,
        att_drop: float = 0.05,
    ) -> None:
        super().__init__()
        if att_channels % num_heads != 0:
            raise ValueError(
                f"att_channels ({att_channels}) must be divisible by num_heads ({num_heads})."
            )

        self.in_channels = in_channels
        self.att_channels = att_channels
        self.embed_dim = att_channels
        self.num_heads = num_heads
        self.att_drop = att_drop

        # Name kept as ``mhatt_256``'s children ``query``/``key``/``value`` so
        # checkpoints trained with att_channels != 256 load without renaming.
        if self.embed_dim != 256:
            self.query = nn.Conv1d(self.in_channels, self.att_channels, kernel_size=1)
            self.key = nn.Conv1d(self.in_channels, self.att_channels, kernel_size=1)
            self.value = nn.Conv1d(self.in_channels, self.att_channels, kernel_size=1)

        self.multihead_attn = nn.MultiheadAttention(
            self.embed_dim,
            self.num_heads,
            batch_first=True,
            dropout=self.att_drop,
        )
        self.apply(self.weight_init)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _channels, length = x.shape

        if self.embed_dim != 256:
            query = self.query(x).view(batch, -1, length).permute(0, 2, 1)
            key = self.key(x).view(batch, -1, length).permute(0, 2, 1)
            value = self.value(x).view(batch, -1, length).permute(0, 2, 1)
            attended, weights = self.multihead_attn(query, key, value)
        else:
            sequence = x.view(batch, -1, length).permute(0, 2, 1)
            attended, weights = self.multihead_attn(sequence, sequence, sequence)

        return attended, weights
