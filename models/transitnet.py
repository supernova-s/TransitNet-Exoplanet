"""TransitNet: 1D convolutional encoder, multi-head attention, and a convolutional head.

The module names (``conv_block``, ``mhatt_256``, ``gap_conv``, ``fc``) are part
of the checkpoint format used by the original weights.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
from torch.nn import init

from models.attention import MultiHeadAttention


class TransitNet(nn.Module):
    """Binary transit classifier for a phase-folded light curve.

    A sample is one folded vector of length ``len_global_lightcurves``
    (4096 in the paper). The network returns one logit per sample. Apply a
    sigmoid and compare with 0.5 for the training-time decision rule.

    The convolutional head is sized so that an input of length 4096 collapses
    to a single time step. Other lengths are not part of the original setup.
    """

    @staticmethod
    def weight_init(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            init.uniform_(module.weight, -0.05, 0.05)
            if module.bias is not None:
                init.zeros_(module.bias)

    def __init__(
        self,
        len_global_lightcurves: int = 4096,
        att_channels: int = 16,
        att_num_heads: int = 8,
        dropout: float = 0.08,
        att_drop: float = 0.05,
        output_classes: int = 1,
        fully_conv: Optional[Sequence[int]] = (128, 64, 32, 16, 8),
        channels_in: Optional[Sequence[int]] = (1, 16, 32, 64, 128),
        channels_out: Optional[Sequence[int]] = (16, 32, 64, 128, 256),
    ) -> None:
        super().__init__()
        if fully_conv is None or len(tuple(fully_conv)) == 0:
            raise ValueError("fully_conv must contain at least one width.")
        if len(tuple(channels_in)) != len(tuple(channels_out)):
            raise ValueError("channels_in and channels_out must have the same length.")

        self.model_type = "TransitNet_GAP_FCN"
        self.dropout = float(dropout)
        self.att_drop = float(att_drop)
        self.len_global_lightcurves = int(len_global_lightcurves)
        self.fully_conv = tuple(int(width) for width in fully_conv)
        self.output_classes = int(output_classes)
        self.att_channels = int(att_channels)
        self.att_num_heads = int(att_num_heads)

        self.conv_block = nn.Sequential()
        for index, (ch_in, ch_out) in enumerate(zip(channels_in, channels_out)):
            # Odd blocks (1, 3, 5, ...) include BatchNorm. Even blocks do not.
            # This alternation is part of the original architecture.
            layers: list[nn.Module] = [
                nn.Conv1d(int(ch_in), int(ch_out), kernel_size=5, padding=2),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=5, stride=2, padding=2),
            ]
            if (index + 1) % 2:
                layers.append(nn.BatchNorm1d(int(ch_out)))
            layers.append(nn.Dropout(self.dropout))
            self.conv_block.append(nn.Sequential(*layers))

        self.mhatt_256 = MultiHeadAttention(
            in_channels=int(tuple(channels_out)[-1]),
            att_channels=self.att_channels,
            num_heads=self.att_num_heads,
            att_drop=self.att_drop,
        )
        self.gap_conv = nn.Conv1d(self.att_channels, 256, kernel_size=3, stride=2, padding=1)

        self.fc = nn.Sequential()
        head_in = self._head_input_channels()
        previous = head_in
        for index, width in enumerate(self.fully_conv):
            in_channels = head_in if index == 0 else previous
            self.fc.append(
                nn.Sequential(
                    nn.Conv1d(in_channels, width, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Dropout(self.dropout),
                )
            )
            previous = width
        self.fc.append(
            nn.Conv1d(self.fully_conv[-1], self.output_classes, kernel_size=3, stride=2, padding=1)
        )
        self.apply(self.weight_init)

    def _head_input_channels(self) -> int:
        """Channel count entering the first head convolution, for this input length."""
        with torch.no_grad():
            hidden = torch.randn(2, 1, self.len_global_lightcurves)
            for layer in self.conv_block:
                hidden = layer(hidden)
            hidden, _weights = self.mhatt_256(hidden)
            hidden = self.gap_conv(hidden.permute(0, 2, 1))
        return int(hidden.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(f"Expected a batch of folded curves with shape (N, T), got {tuple(x.shape)}.")
        batch, length = x.shape
        if length != self.len_global_lightcurves:
            raise ValueError(
                f"Input length {length} does not match the model length {self.len_global_lightcurves}."
            )

        hidden = x.view(batch, 1, length)
        for block in self.conv_block:
            hidden = block(hidden)

        hidden, _weights = self.mhatt_256(hidden)
        hidden = self.gap_conv(hidden.permute(0, 2, 1))
        for layer in self.fc:
            hidden = layer(hidden)

        if hidden.shape[-1] != 1 or hidden.shape[1] != self.output_classes:
            raise RuntimeError(
                "The convolutional head did not reduce the folded curve to one logit. "
                f"Got shape {tuple(hidden.shape)}. The original network is built for length 4096."
            )
        return hidden.view(batch, self.output_classes)


def build_transitnet(model_cfg: dict) -> TransitNet:
    """Construct TransitNet from the ``model`` section of ``configs/default.yaml``."""
    return TransitNet(
        len_global_lightcurves=int(model_cfg["input_length"]),
        att_channels=int(model_cfg["att_channels"]),
        att_num_heads=int(model_cfg["att_num_heads"]),
        dropout=float(model_cfg["dropout"]),
        att_drop=float(model_cfg["attention_dropout"]),
        output_classes=int(model_cfg.get("output_classes", 1)),
        fully_conv=tuple(int(width) for width in model_cfg["fully_conv"]),
        channels_in=tuple(int(width) for width in model_cfg["channels_in"]),
        channels_out=tuple(int(width) for width in model_cfg["channels_out"]),
    )
