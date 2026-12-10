"""Periodic chunk permutation for non-transit light curves.

PCP splits each curve into chunks of a sampled period, then permutes flux
across those chunks. The time axis stays in place. Each written file is one
light curve with ``time`` and ``flux`` only.

Run from the repository root:

    python -m data_prep.pcp --config configs/pcp.yaml

These files are time-domain curves. They are not the 4096-bin folded samples
read by training.
"""

from __future__ import annotations

import argparse
import hashlib
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SUFFIXES = {".npz", ".npy", ".pkl", ".pickle"}


def sample_nonuniform_periods(
    rng: np.random.Generator,
    period_range: tuple[float, float],
    n_periods: int,
    min_spacing: float,
) -> np.ndarray:
    """Draw ``n_periods`` sorted periods inside ``period_range`` with a minimum gap."""
    low, high = float(period_range[0]), float(period_range[1])
    if n_periods <= 0:
        raise ValueError("n_periods must be positive.")
    if low >= high:
        raise ValueError("period_range must satisfy low < high.")
    if n_periods == 1:
        return np.array([rng.uniform(low, high)], dtype=np.float64)

    spacing = float(min_spacing)
    span = high - low
    if (n_periods - 1) * spacing > span:
        spacing = span / (n_periods + 1)

    for _attempt in range(2000):
        draws = np.sort(rng.uniform(low, high, size=n_periods))
        if np.all(np.diff(draws) >= spacing - 1e-9):
            return draws.astype(np.float64)

    edges = np.linspace(low, high, n_periods + 1)
    draws = np.empty(n_periods, dtype=np.float64)
    for index in range(n_periods):
        left = edges[index] + (spacing if index > 0 else 0.0)
        right = edges[index + 1] - (spacing if index < n_periods - 1 else 0.0)
        if right <= left:
            left, right = edges[index], edges[index + 1]
        draws[index] = rng.uniform(left, right)
    return np.sort(draws)


def split_into_period_chunks(time: np.ndarray, period_days: float) -> tuple[list[np.ndarray], bool]:
    """Split sample indices into successive windows of ``period_days``.

    The return value is ``(chunks, has_incomplete_tail)``. A leftover interval
    shorter than one period is kept as its own chunk.
    """
    time = np.asarray(time, dtype=np.float64)
    period = float(period_days)
    if period <= 0:
        raise ValueError("period_days must be positive.")

    start_time = float(time.min())
    end_time = float(time.max())
    span = end_time - start_time
    n_full = int(np.floor(span / period)) if span > 0 else 0

    chunks: list[np.ndarray] = []
    for index in range(n_full):
        start = start_time + index * period
        end = start + period
        chunks.append(np.where((time >= start) & (time < end))[0])

    tail_start = start_time + n_full * period
    tail = np.where(time >= tail_start - 1e-12)[0]
    has_incomplete_tail = False
    if n_full == 0:
        if tail.size:
            chunks = [tail]
    elif tail.size and tail_start < end_time - 1e-9:
        chunks.append(tail)
        has_incomplete_tail = True
    return chunks, has_incomplete_tail


def permute_flux_chunks(
    flux: np.ndarray,
    chunk_indices: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Copy flux between chunks. The time axis is not modified."""
    flux = np.asarray(flux, dtype=np.float64)
    n_chunks = len(chunk_indices)
    if n_chunks < 2:
        raise ValueError("permute_flux_chunks requires at least two chunks.")

    order = rng.permutation(n_chunks)
    flux_out = flux.copy()
    for destination, source in enumerate(order):
        dst_idx = chunk_indices[destination]
        src_idx = chunk_indices[int(source)]
        if dst_idx.size == 0 or src_idx.size == 0:
            continue
        n_copy = min(int(dst_idx.size), int(src_idx.size))
        flux_out[dst_idx[:n_copy]] = flux[src_idx[:n_copy]]
    return flux_out


def load_light_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load ``time`` and ``flux`` and sort them by time.

    Accepted files are ``.npz`` with those keys, ``.npy`` shaped ``(N, 2)`` or
    ``(2, N)``, and a pickle dict with the same keys.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as payload:
            if "time" not in payload.files or "flux" not in payload.files:
                raise KeyError(f"{path} must contain 'time' and 'flux' arrays.")
            time = np.asarray(payload["time"], dtype=np.float64)
            flux = np.asarray(payload["flux"], dtype=np.float64)
    elif suffix == ".npy":
        array = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
        if array.ndim != 2 or 2 not in array.shape:
            raise ValueError(f"{path} must have shape (N, 2) or (2, N), got {array.shape}.")
        if array.shape[1] == 2:
            time, flux = array[:, 0], array[:, 1]
        elif array.shape[0] == 2:
            time, flux = array[0], array[1]
        else:
            raise ValueError(f"{path} must have shape (N, 2) or (2, N), got {array.shape}.")
    elif suffix in {".pkl", ".pickle"}:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        if not isinstance(payload, dict) or "time" not in payload or "flux" not in payload:
            raise ValueError(f"{path} pickle must be a dict with 'time' and 'flux'.")
        time = np.asarray(payload["time"], dtype=np.float64)
        flux = np.asarray(payload["flux"], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported light-curve file: {path}")

    time = np.asarray(time, dtype=np.float64).reshape(-1)
    flux = np.asarray(flux, dtype=np.float64).reshape(-1)
    if time.shape != flux.shape or time.size == 0:
        raise ValueError(f"{path} time and flux must be non-empty 1D arrays of equal length.")
    order = np.argsort(time, kind="mergesort")
    return time[order], flux[order]


def _resolve(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def _format_period(value: float) -> str:
    text = f"{float(value):.5f}".rstrip("0").rstrip(".")
    return text or "0"


def _rng_for_stem(seed: int, stem: str) -> np.random.Generator:
    digest = hashlib.md5(f"{seed}:{stem}".encode(), usedforsecurity=False).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def _list_inputs(paths: Sequence[Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        path = raw.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Light-curve source not found: {path}")
        if path.is_dir():
            candidates = sorted(
                item.resolve()
                for item in path.iterdir()
                if item.is_file() and item.suffix.lower() in _SUFFIXES
            )
            if not candidates:
                raise FileNotFoundError(f"No light-curve files in {path}.")
        else:
            if path.suffix.lower() not in _SUFFIXES:
                raise ValueError(f"Unsupported light-curve file type: {path}")
            candidates = [path]
        for candidate in candidates:
            if candidate not in seen:
                found.append(candidate)
                seen.add(candidate)
    return found


def _load_config(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or not isinstance(config.get("pcp"), dict):
        raise ValueError(f"{path} must contain a 'pcp' mapping.")
    return config["pcp"]


def run_pcp(config: dict[str, Any]) -> Path:
    """Write one ``.npz`` light curve per period and shuffle. Return the batch directory."""
    sources = config.get("tmlc_paths")
    if not isinstance(sources, list) or not sources:
        raise ValueError("pcp.tmlc_paths must be a non-empty list.")
    period_range = config.get("period_range")
    if not isinstance(period_range, (list, tuple)) or len(period_range) != 2:
        raise ValueError("pcp.period_range must be [low, high].")
    low, high = float(period_range[0]), float(period_range[1])
    n_periods = int(config.get("n_periods", 1))
    n_shuffles = int(config.get("n_shuffles", 1))
    min_chunks = int(config.get("min_chunks", 2))
    seed = int(config.get("seed", 42))
    spacing = float(config.get("min_period_spacing", 1.0))
    if n_shuffles <= 0:
        raise ValueError("pcp.n_shuffles must be positive.")
    if min_chunks < 2:
        raise ValueError("pcp.min_chunks must be at least 2.")

    inputs = _list_inputs([_resolve(item) for item in sources])
    out_root = _resolve(config.get("out_root", "data/pcp"))
    batch_dir = out_root / (
        f"{datetime.now().strftime('%Y%m%d%H%M%S')}_pcp_"
        f"p{_format_period(low)}_{_format_period(high)}_n{n_periods}_shuf{n_shuffles}"
    )
    batch_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    for path in inputs:
        time, flux = load_light_curve(path)
        rng = _rng_for_stem(seed, path.stem)
        periods = sample_nonuniform_periods(rng, (low, high), n_periods, spacing)
        for period in periods:
            chunks, _tail = split_into_period_chunks(time, float(period))
            if len(chunks) < min_chunks:
                skipped += 1
                continue
            for shuffle_index in range(n_shuffles):
                shuffled = permute_flux_chunks(flux, chunks, rng)
                name = f"{path.stem}_pcp_p{_format_period(float(period))}"
                if n_shuffles > 1:
                    name = f"{name}_s{shuffle_index}"
                destination = batch_dir / f"{name}.npz"
                if destination.exists():
                    raise FileExistsError(f"Refusing to overwrite {destination}.")
                np.savez_compressed(
                    destination,
                    time=np.asarray(time, dtype=np.float64),
                    flux=np.asarray(shuffled, dtype=np.float64),
                )
                written += 1

    print(f"Batch directory: {batch_dir}")
    print(f"Input curves: {len(inputs)}")
    print(f"Written: {written}")
    print(f"Skipped: {skipped}")
    return batch_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Permute light-curve chunks and write time/flux npz files.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "pcp.yaml")
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else (Path.cwd() / args.config).resolve()
    run_pcp(_load_config(config_path))


if __name__ == "__main__":
    main()
