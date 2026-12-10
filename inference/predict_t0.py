"""Predict the mid-transit time of one phase-folded light curve.

The input is a folded ``flux`` vector on phase ``[0, 1)``, plus the orbital
period in days that was used to fold it. The network locates the dip in phase.
``period_days`` only converts that phase into a time inside one orbit,
``[0, period_days)``.

    python -m inference.predict_t0 \\
        --checkpoint runs/<timestamp>_cv/fold01/checkpoint.pt \\
        --flux path/to/folded.npz \\
        --period 35.2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.signal import convolve, find_peaks

from evaluation.evaluate import load_checkpoint
from models.transitnet import TransitNet
from training.dataset import fill_invalid, minmax_normalize
from training.train import PROJECT_ROOT, load_config, resolve_device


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


def _attention_profile(model: TransitNet, flux: np.ndarray) -> np.ndarray:
    """Mean attention over the query axis, shape ``(L_att,)``."""
    device = next(model.parameters()).device
    hidden = torch.as_tensor(flux, dtype=torch.float32, device=device).view(1, 1, -1)
    for block in model.conv_block:
        hidden = block(hidden)
    _sequence, weights = model.mhatt_256(hidden)
    return torch.mean(weights.squeeze(0), dim=0).detach().cpu().numpy()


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


def predict_t0(
    model: TransitNet,
    flux: np.ndarray,
    period_days: float,
    *,
    threshold_ratio: float = 0.5,
    use_fwhm: bool = True,
) -> dict[str, Any]:
    """Locate the transit inside one folded orbit.

    ``estimated_t0`` is the darkest bin inside the attention support, in days.
    ``estimated_t0_attn`` is the attention-weighted center of that support.
    Both lie in ``[0, period_days)``. Times are ``None`` when no peak is found.
    """
    period = float(period_days)
    if period <= 0.0:
        raise ValueError("period_days must be positive.")
    values = np.asarray(flux, dtype=np.float32).reshape(-1)
    if values.size != model.len_global_lightcurves:
        raise ValueError(
            f"Flux length {values.size} does not match the model length {model.len_global_lightcurves}."
        )

    scaled = minmax_normalize(fill_invalid(values))
    model.eval()
    with torch.no_grad():
        weights = _attention_profile(model, scaled)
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


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.astype(float).tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict mid-transit time for one folded light curve.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--flux", type=Path, required=True, help="Folded .npz with a 1D flux array.")
    parser.add_argument("--period", type=float, required=True, help="Orbital period in days used to fold --flux.")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--threshold-ratio", type=float, default=0.5)
    parser.add_argument("--no-fwhm", action="store_true", help="Use --threshold-ratio instead of half maximum.")
    args = parser.parse_args()

    config = load_config(args.config)
    device = resolve_device(args.device or str(config["runtime"]["device"]))
    model = load_checkpoint(args.checkpoint, config, device)
    with np.load(args.flux, allow_pickle=False) as payload:
        if "flux" not in payload.files:
            raise SystemExit(f"{args.flux} has no 'flux' array.")
        flux = np.asarray(payload["flux"], dtype=np.float32)
    result = predict_t0(
        model,
        flux,
        args.period,
        threshold_ratio=args.threshold_ratio,
        use_fwhm=not args.no_fwhm,
    )
    payload = {key: _json_ready(value) for key, value in result.items()}
    payload["period_days"] = float(args.period)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
