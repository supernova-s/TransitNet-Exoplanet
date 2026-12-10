"""TransitNet: filtering convolutions, multi-head attention, and a fully convolutional head.

The module names (``conv_block``, ``mhatt_256``, ``gap_conv``, ``fc``) are part
of the checkpoint format used by the original weights.

Mid-transit time for one folded curve::

    python -m models.transitnet \\
        --checkpoint runs/<timestamp>_cv/fold01/checkpoint.pt \\
        --flux path/to/folded.npz \\
        --period 35.2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import CubicSpline
from scipy.signal import convolve, find_peaks
from torch.nn import init

from models.attention import MultiHeadAttention


class TransitNet(nn.Module):
    """Binary transit classifier for a phase-folded light curve.

    Three modules do the work. ``conv_block`` is the filtering stack,
    ``mhatt_256`` is multi-head attention, and ``gap_conv`` with ``fc`` is the
    fully convolutional classifier. A sample is one folded vector of length
    ``len_global_lightcurves`` (4096 in the paper). ``forward`` returns one
    logit per sample. Apply a sigmoid and compare with 0.5 for the
    training-time decision rule. ``predict_t0`` reads the attention weights
    and returns a mid-transit time inside one orbit.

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

    def predict_t0(
        self,
        flux: np.ndarray,
        period_days: float,
        *,
        threshold_ratio: float = 0.5,
        use_fwhm: bool = True,
    ) -> dict[str, Any]:
        """Locate the transit inside one folded orbit.

        ``flux`` is a folded vector on phase ``[0, 1)``. Non-finite bins are
        filled and the vector is scaled to ``[0, 1]`` with the training rules.
        ``period_days`` only converts the chosen phase into a time inside one
        orbit, ``[0, period_days)``.

        ``estimated_t0`` is the darkest bin inside the attention support, in
        days. ``estimated_t0_attn`` is the attention-weighted center of that
        support. Both lie in ``[0, period_days)``. Times are ``None`` when no
        peak is found.
        """
        from training.dataset import LightCurveDataset

        period = float(period_days)
        if period <= 0.0:
            raise ValueError("period_days must be positive.")
        values = np.asarray(flux, dtype=np.float32).reshape(-1)
        if values.size != self.len_global_lightcurves:
            raise ValueError(
                f"Flux length {values.size} does not match the model length {self.len_global_lightcurves}."
            )

        scaled = LightCurveDataset.minmax_normalize(LightCurveDataset.fill_invalid(values))
        self.eval()
        with torch.no_grad():
            weights = self._attention_profile(scaled)
        length = int(scaled.size)
        if length > weights.size:
            profile = _upsample(weights, length)
            effective = length
        else:
            profile = weights
            effective = int(weights.size)
        min_width = int(3 * (effective / weights.size)) if length > weights.size else 3
        found = _peak_support(
            profile,
            threshold_ratio=threshold_ratio,
            min_width=max(min_width, 1),
            use_fwhm=use_fwhm,
        )
        empty: dict[str, Any] = {
            "t_0": None,
            "t_a": None,
            "t_b": None,
            "estimated_t0": None,
            "estimated_t0_attn": None,
            "estimated_t0_flux": None,
            "attn_weights": weights,
            "attn_weights_effective": None,
            "use_fwhm": bool(use_fwhm),
            "transit_width": None,
        }
        if found is None:
            return empty

        peak, left, right = found
        t_0 = period * ((peak + 0.5) / effective)
        support = profile[left : right + 1]
        centers = (np.arange(left, right + 1) + 0.5) / effective * period
        weight_sum = float(np.sum(support))
        estimated_t0_attn = float(np.sum(support * centers) / weight_sum) if weight_sum > 0.0 else t_0
        estimated_t0_attn = float(estimated_t0_attn % period)

        if scaled.size != effective:
            grid = np.linspace(0.5, scaled.size - 0.5, scaled.size)
            target = np.linspace(0.5, scaled.size - 0.5, effective)
            folded = np.interp(target, grid, scaled)
        else:
            folded = scaled
        segment = folded[left : right + 1]
        if segment.size == 0:
            estimated_t0_flux = estimated_t0_attn
        else:
            darkest = left + int(np.argmin(segment))
            estimated_t0_flux = float((period * ((darkest + 0.5) / effective)) % period)
            width_bins = right - left
            if width_bins > 0:
                half = width_bins // 2
                new_left = max(0, darkest - half)
                new_right = new_left + width_bins
                if new_right >= effective:
                    new_right = effective - 1
                    new_left = max(0, new_right - width_bins)
                left, right = new_left, new_right

        t_a = period * ((left + 0.5) / effective)
        t_b = period * ((right + 0.5) / effective)
        return {
            "t_0": float(t_0 % period),
            "t_a": float(t_a),
            "t_b": float(t_b),
            "estimated_t0": float(estimated_t0_flux),
            "estimated_t0_attn": estimated_t0_attn,
            "estimated_t0_flux": float(estimated_t0_flux),
            "attn_weights": weights,
            "attn_weights_effective": np.asarray(profile, dtype=np.float64).copy(),
            "use_fwhm": bool(use_fwhm),
            "transit_width": float(t_b - t_a),
        }

    def _attention_profile(self, flux: np.ndarray) -> np.ndarray:
        """Mean attention over the query axis, shape ``(L_att,)``."""
        device = next(self.parameters()).device
        hidden = torch.as_tensor(flux, dtype=torch.float32, device=device).view(1, 1, -1)
        for block in self.conv_block:
            hidden = block(hidden)
        _sequence, weights = self.mhatt_256(hidden)
        return torch.mean(weights.squeeze(0), dim=0).detach().cpu().numpy()


def _peak_support(
    weights: np.ndarray,
    *,
    threshold_ratio: float,
    min_width: int,
    use_fwhm: bool,
) -> Optional[tuple[int, int, int]]:
    """Return ``(peak, left, right)`` for the strongest peak, or ``None``."""
    peaks, _properties = find_peaks(weights)
    if peaks.size == 0:
        return None
    peak = int(peaks[np.argmax(weights[peaks])])
    level = 0.5 * float(weights[peak]) if use_fwhm else float(threshold_ratio) * float(weights[peak])

    left = peak
    while left > 0 and weights[left - 1] >= level:
        left -= 1
    right = peak
    while right < weights.size - 1 and weights[right + 1] >= level:
        right += 1

    width = right - left + 1
    if width < min_width:
        extra = min_width - width
        expand_left = extra // 2
        expand_right = extra - expand_left
        left = max(0, left - expand_left)
        right = min(weights.size - 1, right + expand_right)
    return peak, left, right


def _upsample(weights: np.ndarray, length: int) -> np.ndarray:
    """Cubic interpolation onto ``length`` bins, then a 5-point moving average."""
    source = np.arange(weights.size, dtype=np.float64) + 0.5
    target = np.linspace(0.5, weights.size - 0.5, length)
    dense = np.maximum(CubicSpline(source, weights, bc_type="natural")(target), 0.0)
    dense = convolve(dense.astype(np.float64, copy=False), np.full(5, 0.2), mode="same")
    total = float(np.sum(dense))
    if total > 0.0:
        dense = dense * (float(np.sum(weights)) / total)
    return dense


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.astype(float).tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def main() -> None:
    from evaluation.evaluate import load_checkpoint
    from training.train import PROJECT_ROOT, Trainer

    parser = argparse.ArgumentParser(description="Predict mid-transit time for one folded light curve.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--flux", type=Path, required=True, help="Folded .npz with a 1D flux array.")
    parser.add_argument("--period", type=float, required=True, help="Orbital period in days used to fold --flux.")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--threshold-ratio", type=float, default=0.5)
    parser.add_argument("--no-fwhm", action="store_true", help="Use --threshold-ratio instead of half maximum.")
    args = parser.parse_args()

    config = Trainer.load_config(args.config)
    device = Trainer.resolve_device(args.device or str(config["runtime"]["device"]))
    model = load_checkpoint(args.checkpoint, config, device)
    with np.load(args.flux, allow_pickle=False) as payload:
        if "flux" not in payload.files:
            raise SystemExit(f"{args.flux} has no 'flux' array.")
        flux = np.asarray(payload["flux"], dtype=np.float32)
    result = model.predict_t0(
        flux,
        args.period,
        threshold_ratio=args.threshold_ratio,
        use_fwhm=not args.no_fwhm,
    )
    printed = {key: _json_ready(value) for key, value in result.items()}
    printed["period_days"] = float(args.period)
    print(json.dumps(printed, indent=2))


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


if __name__ == "__main__":
    main()
