<p align="center">
  <img src="assets/logo.png" alt="TransitNet" width="640">
</p>

<p align="center">
  <strong>A compact attention network for low-SNR exoplanet transit searches.</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2606.18932"><img src="https://img.shields.io/badge/arXiv-2606.18932-b31b1b.svg" alt="arXiv"></a>
  <a href="https://arxiv.org/abs/2606.18932"><img src="https://img.shields.io/badge/Astronomy%20%26%20Astrophysics-accepted-0B3A82.svg" alt="Accepted by Astronomy &amp; Astrophysics"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.9+-3776AB.svg" alt="Python 3.9+">
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg" alt="PyTorch 2.1+"></a>
</p>

TransitNet reads one phase-folded light curve, decides whether a transit is present, and places the mid-transit time with a small 1D convolutional encoder and multi-head attention. The model is described in:

> Xingchen Yan, Jian Ge, Qingtian Liu, Kevin Willis, Quanquan Hu, Jiapeng Zhu.
> *TransitNet: A Compact Attention-Augmented Deep Learning Framework for Low-SNR Transit Blind Searches.*
> Accepted by *Astronomy & Astrophysics*.
> Preprint: [arXiv:2606.18932](https://arxiv.org/abs/2606.18932).

This repository trains that classifier on phase-folded samples you have already prepared, scores those samples, and predicts a mid-transit time on one folded curve. Periodic chunk permutation (PCP) writes time-domain negative light curves from existing series. Folding, the injection-recovery campaign, and the search over real Kepler targets stay outside this repository. The **93.0%** Earth-size recovery rate in the paper is that separate experiment.

## What you can run

| | |
| --- | --- |
| **Train** | Five-fold cross-validation on folded transit and non-transit `.npz` files |
| **Evaluate** | Accuracy, precision, recall, F1, ROC, precision-recall, and a confusion matrix |
| **Localize** | Mid-transit time from the attention window on one folded curve |
| **Build negatives** | Periodic chunk permutation of time-domain light curves |

The published network takes 4096 phase bins. Five convolutional stages (1 → 16 → 32 → 64 → 128 → 256) feed an 8-head attention block, then a convolutional classifier. Training uses mean BCE-with-logits and AdamW. Hyperparameters and the run directory are in [Training](docs/training.md).

## Install

Tested with Python 3.9, PyTorch 2.1.0, NumPy 1.24, and PyYAML 6.0. `requirements.txt` allows newer compatible releases. A GPU is optional. The paper batch size of 3072 assumes a large GPU. On a smaller device, lower `optim.batch_size` in [`configs/default.yaml`](configs/default.yaml). That change moves the training trajectory away from the paper run.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./scripts/check_env.sh
```

`./scripts/check_env.sh --strict` also requires the paper package versions, the paper hyperparameters, and readable sample files.

## Quick start

From the repository root, after `data/processed/transit` and `data/processed/non_transit` contain folded `.npz` files. Each file needs a one-dimensional `flux` array of length 4096. The label is the directory the file sits in. The loader contract, including how non-finite bins are filled, is in [Data](docs/data.md).

```bash
python -m training.train --config configs/default.yaml
tensorboard --logdir runs/<timestamp>_cv/tensorboard

python -m evaluation.evaluate \
  --checkpoint runs/<timestamp>_cv/fold01/checkpoint.pt \
  --fold 1

python -m inference.predict_t0 \
  --checkpoint runs/<timestamp>_cv/fold01/checkpoint.pt \
  --flux path/to/folded.npz \
  --period 35.2

python -m data_prep.pcp --config configs/pcp.yaml
```

The trainer names each run `runs/<YYYYMMDDHHMMSS>_cv` and writes `fold01` through `fold05`. `--period` is the orbital period in days used to fold that curve. PCP output is a time-domain light curve, not a training sample.

## Documentation

| Guide | What it covers |
| --- | --- |
| [Data](docs/data.md) | Folded `.npz` layout, scaling on read, PCP light curves |
| [Training](docs/training.md) | Cross-validation, hyperparameters, `runs/`, TensorBoard |
| [Evaluation](docs/evaluation.md) | Classification metrics, ROC, and precision-recall |
| [Transit time](docs/t0.md) | Mid-transit time on one folded curve |

## Scope

Sample construction, phase folding, the Earth-size injection-recovery test, the TLS and BLS comparison, and the search over real Kepler targets are not part of this repository. A checkpoint trained here can be scored on folded samples. Reproducing 93.0% also requires that recovery experiment and its calibrated threshold. Recall of this folded classifier is a different number.

## Layout

```text
TransitNet-Exoplanet/
├── assets/logo.png
├── configs/          default.yaml, pcp.yaml
├── data_prep/        periodic chunk permutation
├── models/           TransitNet and multi-head attention
├── training/         cross-validation trainer, dataset, loss
├── evaluation/       metrics and TensorBoard figures
├── inference/        mid-transit time
├── scripts/          environment check
└── docs/             data, training, evaluation, transit time
```

## Citation

If you use this code, please cite the paper.

```bibtex
@article{yan2026transitnet,
  title   = {TransitNet: A Compact Attention-Augmented Deep Learning Framework for Low-SNR Transit Blind Searches},
  author  = {Yan, Xingchen and Ge, Jian and Liu, Qingtian and Willis, Kevin and Hu, Quanquan and Zhu, Jiapeng},
  journal = {Astronomy \& Astrophysics},
  year    = {2026},
  note    = {Accepted. Preprint: arXiv:2606.18932},
  url     = {https://arxiv.org/abs/2606.18932}
}
```

Machine-readable metadata is in [CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE). Copyright (c) 2026 Xingchen Yan and TransitNet contributors.
