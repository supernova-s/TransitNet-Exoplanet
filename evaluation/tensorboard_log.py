"""TensorBoard scalars and figures for TransitNet training and evaluation.

Tags match the training dashboard:

- ``training/fold_XX/{train_loss,val_loss,test_loss,val_acc}`` at each epoch
- ``test/<tag>/test_loss`` and the ROC, PR, and confusion-matrix figures on
  the restored checkpoint

``<tag>`` is ``fold_01`` during cross-validation and ``heldout`` when a pair of
directories is scored outside a fold. ROC AUC and average precision are drawn
in the figure legends, not as separate scalar charts. Average precision is the
``pr_auc`` field in ``summary.json``. After each finished fold, training
rewrites ``test/mean/metrics``, a text table of the mean and sample standard
deviation of the folds so far.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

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


# Columns of the published five-fold test table, stored as fractions on each fold.
CV_MEAN_FIELDS: tuple[tuple[str, str], ...] = (
    ("accuracy", "Accuracy (%)"),
    ("precision_transit", "Precision (%)"),
    ("recall_transit", "Recall (%)"),
    ("f1_transit", "F1-score (%)"),
    ("tpr_at_fpr_0.01", "TPR @ FPR = 1% (%)"),
    ("recall_at_precision_0.98", "Recall @ precision = 98% (%)"),
)


def cv_mean_metrics(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Mean and sample standard deviation of each test metric across folds.

    A metric that is missing on a fold is left out of that column. ``std`` is
    ``None`` when fewer than two folds have the value.
    """
    if not reports:
        raise ValueError("At least one fold report is required.")
    columns: dict[str, Any] = {}
    for key, _label in CV_MEAN_FIELDS:
        values = [float(report[key]) for report in reports if report.get(key) is not None]
        if not values:
            columns[key] = {"mean": None, "std": None, "n": 0}
            continue
        array = np.asarray(values, dtype=np.float64)
        columns[key] = {
            "mean": float(array.mean()),
            "std": float(array.std(ddof=1)) if array.size > 1 else None,
            "n": int(array.size),
        }
    return {"n_folds": len(reports), "metrics": columns}


def format_cv_mean_text(reports: Sequence[Mapping[str, Any]], *, n_parameters: Optional[int] = None) -> str:
    """Markdown table of cross-validation means, in percent, matching the paper table."""
    summary = cv_mean_metrics(reports)
    n_folds = int(summary["n_folds"])
    if n_folds == 1:
        title = "Test-set metrics for the single trained fold."
        value_header = "Value"
    else:
        title = (
            f"Test-set metrics averaged over {n_folds} folds. "
            "The second number is the sample standard deviation."
        )
        value_header = "Mean ± std"
    lines = [
        title,
        "",
        f"| Metric | {value_header} |",
        "| --- | --- |",
    ]
    for key, label in CV_MEAN_FIELDS:
        column = summary["metrics"][key]
        if column["mean"] is None:
            shown = "—"
        else:
            percent = 100.0 * float(column["mean"])
            if column["std"] is None:
                shown = f"{percent:.1f}"
            else:
                shown = f"{percent:.1f} ± {100.0 * float(column['std']):.1f}"
        lines.append(f"| {label} | {shown} |")
    if n_parameters is not None:
        lines.append(f"| Num. of params (K) | {n_parameters / 1000.0:.1f} |")
    return "\n".join(lines)


def log_cv_mean(
    writer: SummaryWriter,
    reports: Sequence[Mapping[str, Any]],
    *,
    n_parameters: Optional[int] = None,
    step: int = 0,
) -> str:
    """Write the cross-validation mean table to ``test/mean/metrics`` and return the text.

    ``step`` is the number of finished folds. Training calls this after each fold,
    so the text updates before the run ends.
    """
    text = format_cv_mean_text(reports, n_parameters=n_parameters)
    writer.add_text("test/mean/metrics", text, global_step=int(step))
    writer.flush()
    return text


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
