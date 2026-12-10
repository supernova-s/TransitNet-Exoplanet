"""TensorBoard scalars and figures for TransitNet training and evaluation.

Tags match the training dashboard:

- ``training/fold_XX/{train_loss,val_loss,test_loss,val_acc}`` at each epoch
- ``test/<tag>/{test_loss,roc_auc,pr_auc}`` and the ROC, PR, and confusion-matrix
  figures on the restored checkpoint

``<tag>`` is ``fold_01`` during cross-validation and ``heldout`` when a pair of
directories is scored outside a fold. ``pr_auc`` is average precision, the same
number stored in ``summary.json``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.tensorboard import SummaryWriter


def open_writer(log_dir: Path) -> SummaryWriter:
    """Create ``log_dir`` and return a writer for that directory."""
    path = Path(log_dir)
    path.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(path))


def log_epoch(
    writer: SummaryWriter,
    fold: int,
    epoch: int,
    *,
    train_loss: float,
    val_loss: float,
    test_loss: float,
    val_accuracy: float,
) -> None:
    """Record one epoch. ``test_loss`` is the current weights, not the restored checkpoint."""
    prefix = f"training/fold_{fold:02d}"
    step = int(epoch)
    writer.add_scalar(f"{prefix}/train_loss", float(train_loss), step)
    writer.add_scalar(f"{prefix}/val_loss", float(val_loss), step)
    writer.add_scalar(f"{prefix}/test_loss", float(test_loss), step)
    writer.add_scalar(f"{prefix}/val_acc", float(val_accuracy), step)
    writer.flush()


def log_test(
    writer: SummaryWriter,
    tag: str,
    *,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    loss: float | None = None,
    step: int = 0,
) -> None:
    """Write the held-out report, ROC, PR, and confusion matrix for one tag.

    ROC and PR figures are omitted when ``labels`` contain a single class.
    ``step`` is the fold number during training and 0 for a directory score.
    """
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.shape != s.shape:
        raise ValueError("labels and scores must have the same length.")
    prefix = f"test/{tag}"
    if loss is not None:
        writer.add_scalar(f"{prefix}/test_loss", float(loss), int(step))

    predictions = (s >= threshold).astype(np.int64)
    report = classification_report(
        y,
        predictions,
        labels=[0, 1],
        target_names=["non-transit", "transit"],
        digits=4,
        zero_division=0,
    )
    writer.add_text(f"{prefix}/classification_report", f"```\n{report}\n```", global_step=int(step))

    if np.unique(y).size < 2:
        writer.flush()
        return

    roc_auc = float(roc_auc_score(y, s))
    pr_auc = float(average_precision_score(y, s))
    writer.add_scalar(f"{prefix}/roc_auc", roc_auc, int(step))
    writer.add_scalar(f"{prefix}/pr_auc", pr_auc, int(step))

    fpr, tpr, _thresholds = roc_curve(y, s)
    fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
    ax_roc.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title(f"ROC ({tag})")
    ax_roc.legend(loc="lower right")
    fig_roc.tight_layout()
    writer.add_figure(f"{prefix}/ROC", fig_roc, global_step=int(step), close=True)

    precision, recall_axis, _pr_thresholds = precision_recall_curve(y, s)
    fig_pr, ax_pr = plt.subplots(figsize=(5, 4))
    ax_pr.plot(recall_axis, precision, label=f"AP = {pr_auc:.4f}")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title(f"PR ({tag})")
    ax_pr.legend(loc="upper right")
    fig_pr.tight_layout()
    writer.add_figure(f"{prefix}/PR", fig_pr, global_step=int(step), close=True)

    matrix = confusion_matrix(y, predictions, labels=[0, 1])
    fig_cm, ax_cm = plt.subplots(figsize=(4, 4))
    image = ax_cm.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
    fig_cm.colorbar(image, ax=ax_cm, fraction=0.046)
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["0", "1"])
    ax_cm.set_yticklabels(["0", "1"])
    ax_cm.set_xlabel("Predicted label")
    ax_cm.set_ylabel("True label")
    ax_cm.set_title(f"Confusion matrix ({tag})")
    midpoint = float(matrix.max()) / 2.0 if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax_cm.text(
                col,
                row,
                format(int(matrix[row, col]), "d"),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > midpoint else "black",
            )
    fig_cm.tight_layout()
    writer.add_figure(f"{prefix}/confusion_matrix", fig_cm, global_step=int(step), close=True)
    writer.flush()
