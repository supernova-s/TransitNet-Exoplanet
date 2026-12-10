# TransitNet-Exoplanet

Training and evaluation code for **TransitNet**, the transit classifier from

> Xingchen Yan, Jian Ge, Qingtian Liu, Kevin Willis, Quanquan Hu, Jiapeng Zhu.
> *TransitNet: A Compact Attention-Augmented Deep Learning Framework for Low-SNR Transit Blind Searches.*
> Accepted by *Astronomy & Astrophysics*.
> Preprint: [arXiv:2606.18932](https://arxiv.org/abs/2606.18932).

This repository is the training and evaluation framework. It expects a directory of phase-folded samples that you have already prepared. It contains:

- the TransitNet architecture (1D convolutions, 8-head attention, convolutional head);
- 5-fold training with the original optimizer, loss, and split;
- an evaluation script for accuracy, transit precision / recall / F1, ROC-AUC, and PR-AUC.

It does not contain light curves, sample construction, detrending, the TLS/BLS comparison, or the Earth-size injection-recovery experiment. The **93.0% recovery rate** in the paper is a result of that injection-recovery experiment. `evaluation/evaluate.py` does not recompute it. See [Scope](#scope) and [Data](#data).

If you use this code, please cite the paper. A BibTeX entry is in [CITATION.cff](CITATION.cff).

## Dependencies

Tested against the research environment:

| Package | Version used for the paper runs |
| --- | --- |
| Python | 3.9 |
| PyTorch | 2.1.0 |
| NumPy | 1.24 |
| PyYAML | 6.0 |
| scikit-learn | 1.3 or newer (1.6 in the research environment) |

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_env.py
```

`requirements.txt` allows newer compatible releases. A GPU is optional. The original batch size of 3072 assumes a large GPU; reduce `optim.batch_size` in `configs/default.yaml` on smaller devices. That change moves the training trajectory away from the paper run.

Run the checker from the repository root after installing. It exits 0 when this machine can import the stack and read the config. See [Environment check](#environment-check).

## Environment check

`scripts/check_env.py` compares the current machine with the experiment YAML the trainer will read. The default file is `configs/default.yaml`.

```bash
python scripts/check_env.py
python scripts/check_env.py --config configs/default.yaml
python scripts/check_env.py --strict
python scripts/check_env.py --json
```

Each line starts with a text mark, all one column wide and drawn in the terminal font: `✓` passed, `!` warning, `✗` failed. The process exits 0 when nothing failed, and 1 otherwise. `--json` prints the same checks with the words `PASS`, `WARN`, and `FAIL`.

What it checks:

| Check | Failure means |
| --- | --- |
| Python and `requirements.txt` | Python is older than 3.9, or a package is missing or below its minimum |
| Working directory | Reported only as a warning when you are not at the repository root, where relative data paths are resolved |
| Config sections | The YAML is missing a section the trainer reads |
| Paper hyperparameters | Reported as a warning when model, optimizer, schedule, or threshold differ from the original run |
| Device | `runtime.device` asks for CUDA and CUDA is not available |
| Data loader workers | `num_workers` is not an integer >= 0. A value above the visible CPU count is a warning |
| Output directory | `runtime.output_dir` cannot be created |
| Transit and non-transit data | A sampled `.npz` is unreadable or its `flux` vector is not 1D of `model.input_length`. Missing directories are a warning |
| Optimizer and a forward/backward step | The named optimizer or TransitNet cannot run one step on the resolved device |
| Batch memory | On CUDA, a warning when a linear estimate of `optim.batch_size` exceeds about 90% of free GPU memory |

A clone with no sample files still passes when the software stack is fine. Those data lines stay warnings so you can see what is left to prepare. `--strict` turns the warnings into failures: paper package versions (Python 3.9, PyTorch 2.1.0, NumPy 1.24, PyYAML 6.0; scikit-learn and tqdm stay minimum-only), hyperparameter drift, missing data, CPU fallback, and a tight memory estimate. Use `--strict` when the goal is to match the original run, and the default mode when the goal is to see whether the code can start.

`configs/default.yaml` is the portable setup: paths under `data/processed/`, `device: auto`, and `num_workers: 0`. The checker resolves relative paths from the current directory, as `training/train.py` does.

The memory line is an estimate from two small batches. It does not replace a short training step on your GPU. The script does not download data and does not write a run directory.

## Data

Prepare the two directories named in `configs/default.yaml` before training. This repository does not build those files. The original config expects:

```text
data/processed/transit/        label 1
data/processed/non_transit/    label 0
```

Nested directories are included. The label is which directory the file is in. A `label` array inside the file, if present, is ignored. Files are listed recursively as `*.npz` and sorted by full path: every transit path first, then every non-transit path. Cross-validation indices follow that order, so adding or renaming a file changes the split.

### File type

One sample is one NumPy `.npz` file (the zip archive written by `numpy.savez` or `numpy.savez_compressed`). The loader opens it with `numpy.load(..., allow_pickle=False)`, so the archive must contain only numeric arrays.

### Arrays inside one file

| Key | Required | dtype on disk | shape | Meaning |
| --- | --- | --- | --- | --- |
| `flux` | yes | floating point, read as `float32` | `(4096,)` | one phase-folded light curve. Index `i` is phase bin `i`, with phase in `[0, 1)` split into `model.input_length` equal bins (4096 in the original config). Values are bin means, **not** min-max scaled |
| any other key | no | — | — | ignored. `period` and `label` are not read |

`flux` must be one-dimensional. Its length must equal `model.input_length`. A length other than 4096 is valid only if that config field is changed to the same length.

### What the loader does on read

Non-finite bins (`NaN`, `+inf`, `-inf`) are replaced by the median of the finite bins in that file. If every bin is non-finite, the vector becomes zeros. The vector is then scaled to `[0, 1]` with a per-sample min-max. A constant vector becomes zeros. That scaling is not stored back to disk.

A training batch after this step is:

```text
light_curve: float32, shape (N, 4096)
labels:      int64,   shape (N,)

0: Non-transit
1: Transit
```

## Train

From the repository root, after the two directories in `configs/default.yaml` contain `.npz` files:

```bash
python -m training.train --config configs/default.yaml
```

Artifacts:

```text
runs/<timestamp>_cv/
    config.yaml
    summary.json
    fold01/
        checkpoint.pt    # best validation weights, plus the model config
        history.csv
```

`checkpoint.pt` is a dictionary with `state_dict`, `model`, `best_val_accuracy`, and `threshold`. `evaluation/evaluate.py` also accepts a raw `state_dict` whose keys match this architecture.

Early stopping restores the weights with the highest validation accuracy. That accuracy is measured on a class-balanced resampled pass, which is the same rule as the training code used for the paper. The test numbers in `summary.json` are computed by visiting each test sample once.

## Hyperparameters

Values in `configs/default.yaml`:

| Parameter | Value |
| --- | --- |
| Input length | 4096 phase bins |
| Convolution channels | 1 → 16 → 32 → 64 → 128 → 256 |
| Attention embedding dimension | 16 (`att_channels`) |
| Attention heads | 8 |
| Convolution dropout | 0.08 |
| Attention dropout | 0.05 |
| Head widths | 128, 64, 32, 16, 8, then 1 logit |
| Weight initialization | uniform on `[-0.05, 0.05]`, biases zero |
| Loss | mean BCE-with-logits |
| Optimizer | AdamW |
| Learning rate | `8e-4` |
| Weight decay | `1e-6` |
| Batch size | 3072 |
| Max epochs | 30 |
| Early stopping | patience 5, minimum accuracy gain 0.001 |
| Seed | 42 |
| Folds | 5, shuffled |
| Validation fraction | 0.2 of each fold's training pool (stratified) |
| Decision threshold | 0.5 on `sigmoid(logit)` |

Odd convolutional blocks (1, 3, 5) include batch normalization. Even blocks do not. There is no learning-rate schedule and no data augmentation.

The research training file also listed `epoch: 50` and `dataset_rate: 1`. The trainer did not read either field. The schedule that ran is 30 epochs (`iter` in the model config), with the early stopping above, on the full dataset.

## Evaluate

Score one cross-validation test fold. The fold index follows the same seed and file order as training, so the directories must be the ones used for that run.

```bash
python -m evaluation.evaluate \
  --config configs/default.yaml \
  --checkpoint runs/<timestamp>_cv/fold01/checkpoint.pt \
  --fold 1
```

Score every file in a pair of directories, with no cross-validation split:

```bash
python -m evaluation.evaluate \
  --config configs/default.yaml \
  --checkpoint runs/<timestamp>_cv/fold01/checkpoint.pt \
  --transit-dir data/processed/transit \
  --non-transit-dir data/processed/non_transit \
  --output report.json
```

Reported quantities, with transit as the positive class:

- accuracy
- precision, recall, and F1
- ROC-AUC and precision-recall AUC (average precision)
- confusion matrix at the threshold in the config (default 0.5)

Recall here is the fraction of folded transit vectors scored above that threshold. It is a different number from the paper's 93.0% recovery rate.

## Scope

This release covers the model, the folded-sample file format, training, and classification metrics.

Sample construction, the Earth-size and sub-Earth injection-recovery test, the TLS and BLS comparison, transit-midpoint estimates, and the search over real Kepler targets stay outside this repository. A checkpoint trained here can be scored with `evaluation/evaluate.py` on folded samples only. Reproducing 93.0% also requires that separate recovery experiment and its calibrated threshold.

## Layout

```text
TransitNet-Exoplanet/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── configs/
│   └── default.yaml
├── scripts/
│   └── check_env.py
├── models/
│   ├── transitnet.py
│   └── attention.py
├── training/
│   ├── train.py
│   ├── dataset.py
│   └── losses.py
└── evaluation/
    └── evaluate.py
```
