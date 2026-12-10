# Evaluation

These metrics describe the folded transit / non-transit classifier. Transit is the positive class. Recall here is the fraction of folded transit vectors scored above the decision threshold. It is a different number from the paper's 93.0% recovery rate.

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

`--transit-dir` and `--non-transit-dir` can be repeated. Both are required together.

Reported quantities, at the threshold in the config (default 0.5 on `sigmoid(logit)`):

- loss (mean BCE-with-logits)
- accuracy
- precision, recall, and F1 for the transit class
- ROC-AUC and precision-recall AUC (average precision)
- true-positive rate at a false-positive rate of 1%
- recall at 98% precision, omitted when the precision-recall curve never reaches 98%
- confusion matrix `[[tn, fp], [fn, tp]]`

ROC-AUC and PR-AUC are omitted when the scored set contains only one class.

## TensorBoard

`--logdir` writes one event file for this score. It does not start a server.

```bash
python -m evaluation.evaluate \
  --checkpoint runs/<timestamp>_cv/fold01/checkpoint.pt \
  --fold 1 \
  --logdir runs/eval_tb
tensorboard --logdir runs/eval_tb
```

A fold score is tagged `test/fold_01`. A directory score is tagged `test/heldout`. The step is the fold number, or 0 for a directory score.

| Tag | What it shows |
| --- | --- |
| `test_loss` | Mean BCE-with-logits |
| `ROC` | ROC curve. The legend is the ROC AUC |
| `PR` | Precision-recall curve. The legend is average precision |
| `confusion_matrix` | Counts at the decision threshold |
| `classification_report` | Precision, recall, and F1 for both classes |

ROC AUC and average precision are not separate scalar charts. A one-class set omits the ROC and PR figures. True-positive rate at 1% false-positive rate and recall at 98% precision are printed and written to the JSON report. Their cross-fold mean is the training tag `test/mean/metrics` in [Training](training.md), not a tag this command writes.

`foldNN/scores.npz` from training stores `labels`, `scores`, and `logits` from the restored checkpoint. Those arrays redraw the ROC and PR curves without another forward pass.
