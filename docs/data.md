# Data

Training reads phase-folded samples. PCP writes a different product: time-domain light curves. This repository does not fold light curves and does not build the injection-recovery set.

## Folded samples

Prepare the two directories named in `configs/default.yaml` before training:

```text
data/processed/transit/        label 1
data/processed/non_transit/    label 0
```

Nested directories are included. The label is which directory the file is in. A `label` array inside the file, if present, is ignored. Files are listed recursively as `*.npz` and sorted by full path: every transit path first, then every non-transit path. Cross-validation indices follow that order, so adding or renaming a file changes the split.

Relative paths in the training config are resolved from the current working directory. Run commands from the repository root.

### File type

One sample is one NumPy `.npz` file. The loader opens it with `numpy.load(..., allow_pickle=False)`.

| Key | Required | dtype on disk | shape | Meaning |
| --- | --- | --- | --- | --- |
| `flux` | yes | floating point, read as `float32` | `(4096,)` | one phase-folded light curve. Index `i` is phase bin `i`, with phase in `[0, 1)` split into `model.input_length` equal bins. Values are bin means, not min-max scaled |
| any other key | no | — | — | ignored. `period` and `label` are not read |

`flux` must be one-dimensional and its length must equal `model.input_length`.

### What the loader does on read

Non-finite bins (`NaN`, `+inf`, `-inf`) are replaced by the median of the finite bins in that file. If every bin is non-finite, the vector becomes zeros. The vector is then scaled to `[0, 1]` with a per-sample min-max. A constant vector becomes zeros. That scaling is not written back to disk.

A training batch after this step is `float32` light curves of shape `(N, 4096)` and `int64` labels of shape `(N,)`. Label 1 is transit.

## Periodic chunk permutation

PCP builds negative light curves from existing time series. It samples chunk widths inside `period_range`, splits each curve on the time axis, and permutes flux across chunks. The time stamps stay in their original order. Local noise statistics remain; long-period coherence does not.

```bash
python -m data_prep.pcp --config configs/pcp.yaml
```

Paths in `configs/pcp.yaml` are resolved from the repository root.

Input files, listed directly in each `tmlc_paths` entry (not recursively):

- `.npz` with `time` and `flux`
- `.npy` shaped `(N, 2)` or `(2, N)`, columns or rows `(time, flux)`
- a pickle dict with `time` and `flux`

Curves are sorted by time before they are split. A curve with fewer than `min_chunks` chunks at a sampled period is skipped.

Each result is one compressed `.npz` under `data/pcp/<batch>/`:

```text
time   float64, shape (N,)
flux   float64, shape (N,)
```

The file name is `<stem>_pcp_p<period>.npz`. When `n_shuffles` is greater than 1, the name also includes `_s<index>`. No plots, diagnostics, or metadata files are written.

The random number generator for each source file is derived from `seed` and the file stem, so the same inputs and config produce the same permutations.

These files are not training samples. Classification still requires a folded `flux` vector of length 4096 in `data/processed/`.
