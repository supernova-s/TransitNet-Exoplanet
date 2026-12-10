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
- confusion matrix `[[tn, fp], [fn, tp]]`

ROC-AUC and PR-AUC are omitted when the scored set contains only one class.

## TensorBoard

`--logdir` writes the same test figures as training. It does not start a server.

```bash
python -m evaluation.evaluate \
  --checkpoint runs/<timestamp>_cv/fold01/checkpoint.pt \
  --fold 1 \
  --logdir runs/eval_tb
tensorboard --logdir runs/eval_tb
```

A fold score uses the tags `test/fold_01/*`. A directory score uses `test/heldout/*`. The curves are ROC, precision-recall, and the confusion matrix, plus `test_loss`, `roc_auc`, `pr_auc`, and the classification report.

Training already writes `foldNN/scores.npz` with `labels`, `scores`, and `logits` from the restored checkpoint. Those arrays are enough to redraw the ROC and PR curves without another forward pass.
