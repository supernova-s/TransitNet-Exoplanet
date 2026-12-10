"""Folded light-curve dataset used by TransitNet training and evaluation.

Each sample is one ``.npz`` file. The label is the directory the file lives
in: transit directories are label 1, non-transit directories are label 0.
The loader reads only the ``flux`` array. See the README for the file layout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

PathLike = Union[str, Path]


class LightCurveDataset(Dataset):
    """Binary dataset of phase-folded light curves.

    Files are discovered with a recursive ``*.npz`` search. Transit paths are
    stored first, then non-transit paths, each group sorted by full path.
    Cross-validation indices refer to this order, so adding or renaming a file
    changes the split.

    On read, non-finite bins are replaced by the median of the finite bins and
    the vector is scaled to ``[0, 1]`` with a per-sample min-max. The saved
    ``.npz`` flux is not min-max scaled; that step happens here.
    """

    def __init__(self, transit_dirs: Sequence[PathLike], non_transit_dirs: Sequence[PathLike]) -> None:
        self.transit_dirs = self._require_dirs(transit_dirs, "transit")
        self.non_transit_dirs = self._require_dirs(non_transit_dirs, "non_transit")

        transit_paths = self._collect_npz(self.transit_dirs)
        non_transit_paths = self._collect_npz(self.non_transit_dirs)
        if not transit_paths:
            raise ValueError(f"No .npz files under transit directories: {self.transit_dirs}")
        if not non_transit_paths:
            raise ValueError(f"No .npz files under non-transit directories: {self.non_transit_dirs}")

        self.sample_paths: list[Path] = transit_paths + non_transit_paths
        self.labels = torch.cat(
            (
                torch.ones(len(transit_paths), dtype=torch.long),
                torch.zeros(len(non_transit_paths), dtype=torch.long),
            )
        )
        self.n_transit = len(transit_paths)
        self.n_non_transit = len(non_transit_paths)
        self.seq_len = int(self._read_flux(transit_paths[0]).size)

    def __len__(self) -> int:
        return len(self.sample_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        flux = self._read_flux(self.sample_paths[index])
        if flux.size != self.seq_len:
            raise ValueError(
                f"{self.sample_paths[index]} has length {flux.size}; expected {self.seq_len}."
            )
        flux = self.minmax_normalize(self.fill_invalid(flux))
        return torch.from_numpy(flux), self.labels[index]

    def class_balanced_sampler(self, indices: np.ndarray) -> WeightedRandomSampler:
        """Inverse-frequency sampler over the rows at ``indices``.

        Each draw contains ``2 * max(class_count)`` samples with replacement, so
        one pass is class-balanced and is not a single pass over the split.
        Validation accuracy used for early stopping is measured on this sampler.
        The evaluation script scores every test sample once and does not use it.
        """
        labels = self.labels[torch.as_tensor(indices, dtype=torch.long)].view(-1)
        counts = torch.bincount(labels, minlength=2)
        if int(counts[0]) == 0 or int(counts[1]) == 0:
            raise ValueError("A split contains only one class, so balanced sampling is undefined.")

        weights = (1.0 / counts.to(torch.float64))[labels]
        num_samples = int(2 * torch.max(counts).item())
        return WeightedRandomSampler(
            weights=weights.to(torch.double),
            num_samples=num_samples,
            replacement=True,
        )

    @staticmethod
    def _require_dirs(dirs: Sequence[PathLike], name: str) -> list[Path]:
        if isinstance(dirs, (str, Path)):
            items: Sequence[PathLike] = [dirs]
        else:
            items = list(dirs)
        if not items:
            raise ValueError(f"At least one {name} directory is required.")

        resolved: list[Path] = []
        seen: set[Path] = set()
        for item in items:
            path = Path(item).expanduser().resolve()
            if not path.is_dir():
                raise FileNotFoundError(f"{name} directory not found: {path}")
            if path not in seen:
                seen.add(path)
                resolved.append(path)
        return resolved

    @staticmethod
    def _collect_npz(dirs: Sequence[Path]) -> list[Path]:
        files: list[Path] = []
        for directory in dirs:
            files.extend(path for path in directory.rglob("*.npz") if path.is_file())
        return sorted(files)

    @staticmethod
    def fill_invalid(flux: np.ndarray) -> np.ndarray:
        """Replace NaN and infinity with the median of the finite values."""
        values = np.asarray(flux, dtype=np.float32).reshape(-1).copy()
        finite = np.isfinite(values)
        if not finite.any():
            return np.zeros_like(values)
        fill_value = float(np.median(values[finite]))
        values[~finite] = fill_value
        return values

    @staticmethod
    def minmax_normalize(flux: np.ndarray) -> np.ndarray:
        """Scale one light curve to ``[0, 1]``. A constant curve becomes zeros."""
        values = np.asarray(flux, dtype=np.float32).reshape(-1)
        low = float(values.min())
        high = float(values.max())
        if high > low:
            scaled = (values - low) / (high - low)
        else:
            scaled = np.zeros_like(values)
        return np.ascontiguousarray(scaled, dtype=np.float32)

    @staticmethod
    def _read_flux(path: Path) -> np.ndarray:
        with np.load(path, allow_pickle=False) as payload:
            if "flux" not in payload.files:
                raise KeyError(f"{path} has no 'flux' array.")
            flux = np.asarray(payload["flux"], dtype=np.float32)
        if flux.ndim != 1:
            raise ValueError(f"{path} flux must be 1D, got shape {flux.shape}.")
        return flux
