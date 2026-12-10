# Training

From the repository root, after the folded directories in [Data](data.md) are in place:

```bash
python -m training.train --config configs/default.yaml
```

`--output-dir` replaces `runtime.output_dir`. `--folds N` trains only the first N splits of `runtime.k_folds` and leaves that value unchanged. The run directory is always `<output>/<YYYYMMDDHHMMSS>_cv` under the repository root when you use the default `runs`.

## What one run does

1. Shuffle all folded samples with `KFold(k_folds, shuffle=True, random_state=seed)`.
2. Hold out `val_fraction` of each training pool with a stratified split when both classes have at least two samples. The stratified split seed is `seed + fold`.
3. Draw class-balanced minibatches with replacement on the fit and validation sets. Early stopping watches validation accuracy on that balanced draw.
4. On every epoch, score the test split once with the weights of that epoch and record `test_loss`. Early stopping does not read this number.
5. Restore the weights with the highest validation accuracy and score every test sample once. Those are the metrics in `summary.json` and the ROC / PR figures.

The loss is mean BCE-with-logits. The optimizer is AdamW. There is no learning-rate schedule and no augmentation. Odd convolutional blocks (1, 3, and 5) include batch normalization. Weights are initialized uniformly on `[-0.05, 0.05]`, and biases are zero.

The research training file also listed `epoch: 50` and `dataset_rate: 1`. This trainer does not read either field. The schedule that ran is `runtime.epochs` (30) with the early stopping below.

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
| Learning rate | `8e-4` |
| Weight decay | `1e-6` |
| Batch size | 3072 |
| Max epochs | 30 |
| Early stopping | patience 5, minimum accuracy gain 0.001 |
| Seed | 42 |
| Folds | 5, shuffled |
| Validation fraction | 0.2 of each fold's training pool |
| Decision threshold | 0.5 on `sigmoid(logit)` |

## Run directory

```text
runs/<timestamp>_cv/
    config.yaml
    train.log
    splits.json
    summary.json
    tensorboard/
    fold01/
        checkpoint.pt
        history.csv
        scores.npz
    fold02/ ...
```

`train.log` is the trainer's stdout and stderr for that run. `checkpoint.pt` contains `state_dict`, `model`, `best_val_accuracy`, and `threshold`. `history.csv` columns are `epoch`, `train_loss`, `val_loss`, `test_loss`, and `val_accuracy`. The `test_loss` column is the current epoch. `scores.npz` stores `labels`, `scores`, and `logits` from the restored checkpoint, one row per test sample. `summary.json` repeats the classification report for that pass and includes `test.loss`. `splits.json` stores fold sizes, not the index lists.

## TensorBoard

```bash
tensorboard --logdir runs/<timestamp>_cv/tensorboard
```

Scalars, with the step equal to the epoch:

- `training/fold_01/train_loss`
- `training/fold_01/val_loss`
- `training/fold_01/test_loss`
- `training/fold_01/val_acc`

After the best weights are restored, the test tags use the fold number as the step:

| Tag | What it shows |
| --- | --- |
| `test/fold_01/test_loss` | Mean BCE-with-logits of the restored checkpoint |
| `test/fold_01/ROC` | ROC curve. The legend is the ROC AUC |
| `test/fold_01/PR` | Precision-recall curve. The legend is average precision |
| `test/fold_01/confusion_matrix` | Counts at the decision threshold |
| `test/fold_01/classification_report` | Precision, recall, and F1 for both classes |
| `test/mean/metrics` | Text table of the finished folds. Rewritten after each fold; the step is how many folds are included |

With two or more folds, `test/mean/metrics` reports the mean and the sample standard deviation, in percent: accuracy, precision, recall, F1, true-positive rate at 1% false-positive rate, and recall at 98% precision, plus the parameter count. One finished fold prints the value alone. The same columns are in `summary.json` under `mean`.

`training/fold_01/test_loss` is the last weights of an epoch. `test/fold_01/test_loss` is the checkpoint kept for its validation accuracy. A one-class test split omits the ROC and PR figures, and the AUC fields in `summary.json` are `null`.
