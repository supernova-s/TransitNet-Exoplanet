"""Score a trained TransitNet checkpoint on folded light curves.

Examples, from the repository root:

    python -m evaluation.evaluate \\
        --config configs/default.yaml \\
        --checkpoint runs/<timestamp>_cv/fold01/checkpoint.pt \\
        --fold 1

    python -m evaluation.evaluate \\
        --config configs/default.yaml \\
        --checkpoint path/to/checkpoint.pt \\
        --transit-dir data/processed/transit \\
        --non-transit-dir data/processed/non_transit \\
        --logdir runs/eval_tb

The second form scores every file in the two directories. It does not apply
the cross-validation split. ``--logdir`` writes the same TensorBoard test
figures as training and is optional.

These metrics describe the folded transit / non-transit classifier. They are
not the 93.0% Earth-size recovery rate in the paper. That rate comes from a
separate period-grid injection-recovery experiment, which is outside this
repository.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from evaluation.tensorboard_log import log_test, open_writer
from models.transitnet import build_transitnet
from training.dataset import LightCurveDataset
from training.losses import binary_logits_loss
from training.train import (
    PROJECT_ROOT,
    collect_scores,
    dataset_from_config,
    iter_folds,
    load_config,
    resolve_device,
    make_loader,
    set_seed,
)


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, max_fpr: float = 0.01) -> Optional[float]:
    """Largest true-positive rate among ROC points with false-positive rate at most ``max_fpr``."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if np.unique(y).size < 2:
        return None
    fpr, tpr, _thresholds = roc_curve(y, np.asarray(scores, dtype=np.float64).reshape(-1))
    eligible = tpr[fpr <= max_fpr]
    if eligible.size == 0:
        return float(tpr[0])
    return float(eligible.max())


def recall_at_precision(
    labels: np.ndarray,
    scores: np.ndarray,
    min_precision: float = 0.98,
) -> Optional[float]:
    """Largest recall among precision-recall points with precision at least ``min_precision``."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if np.unique(y).size < 2:
        return None
    precision, recall, _thresholds = precision_recall_curve(y, np.asarray(scores, dtype=np.float64).reshape(-1))
    eligible = recall[precision >= min_precision]
    if eligible.size == 0:
        return None
    return float(eligible.max())


def metric_report(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Classification metrics at ``threshold`` on sigmoid scores.

    Transit is the positive class (label 1). ``roc_auc`` and ``pr_auc`` are
    omitted when the scored set contains only one class. ``tpr_at_fpr_0.01`` is
    the true-positive rate at a false-positive rate of 1%. ``recall_at_precision_0.98``
    is the recall at 98% precision, or ``None`` when the curve never reaches it.
    """
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if labels.shape != scores.shape:
        raise ValueError("labels and scores must have the same length.")

    predictions = (scores >= threshold).astype(np.int64)
    report: dict[str, Any] = {
        "threshold": float(threshold),
        "n": int(labels.size),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_transit": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "recall_transit": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "f1_transit": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "tpr_at_fpr_0.01": tpr_at_fpr(labels, scores, max_fpr=0.01),
        "recall_at_precision_0.98": recall_at_precision(labels, scores, min_precision=0.98),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }
    if np.unique(labels).size > 1:
        report["roc_auc"] = float(roc_auc_score(labels, scores))
        report["pr_auc"] = float(average_precision_score(labels, scores))
    else:
        report["roc_auc"] = None
        report["pr_auc"] = None
    return report


def load_checkpoint(path: Path, config: dict[str, Any], device: torch.device) -> torch.nn.Module:
    """Load a training checkpoint or a raw ``state_dict``."""
    payload = torch.load(Path(path), map_location=device)
    model_cfg = config["model"]
    if isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
        if isinstance(payload.get("model"), dict):
            model_cfg = payload["model"]
    elif isinstance(payload, dict) and all(torch.is_tensor(value) for value in payload.values()):
        state_dict = payload
    else:
        raise TypeError(f"Unrecognized checkpoint format: {path}")

    keys = [str(key) for key in state_dict]
    if keys and all(key.startswith("module.") for key in keys):
        state_dict = {key.replace("module.", "", 1): value for key, value in state_dict.items()}

    model = build_transitnet(model_cfg).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def _print_report(report: dict[str, Any]) -> None:
    matrix = report["confusion_matrix"]
    print(f"n = {report['n']}")
    print(f"threshold = {report['threshold']}")
    if "loss" in report:
        print(f"loss = {report['loss']:.4f}")
    print(f"accuracy = {report['accuracy']:.4f}")
    print(f"precision (transit) = {report['precision_transit']:.4f}")
    print(f"recall (transit) = {report['recall_transit']:.4f}")
    print(f"f1 (transit) = {report['f1_transit']:.4f}")
    if report.get("tpr_at_fpr_0.01") is not None:
        print(f"tpr at fpr 1% = {report['tpr_at_fpr_0.01']:.4f}")
    if report.get("recall_at_precision_0.98") is not None:
        print(f"recall at precision 98% = {report['recall_at_precision_0.98']:.4f}")
    if report["roc_auc"] is not None:
        print(f"roc_auc = {report['roc_auc']:.4f}")
        print(f"pr_auc = {report['pr_auc']:.4f}")
    print("confusion matrix [[tn, fp], [fn, tp]] =")
    print(f"  {matrix[0]}")
    print(f"  {matrix[1]}")


def _log_if_requested(
    logdir: Optional[Path],
    tag: str,
    scored: dict[str, Any],
    threshold: float,
    *,
    step: int,
) -> None:
    if logdir is None:
        return
    writer = open_writer(logdir)
    try:
        log_test(
            writer,
            tag,
            labels=scored["labels"],
            scores=scored["scores"],
            threshold=threshold,
            loss=float(scored["loss"]),
            step=step,
        )
    finally:
        writer.close()


def evaluate_split(
    config: dict[str, Any],
    checkpoint: Path,
    *,
    fold: int,
    device_name: Optional[str] = None,
    logdir: Optional[Path] = None,
) -> dict[str, Any]:
    runtime = config["runtime"]
    set_seed(int(runtime["seed"]))
    device = resolve_device(device_name or str(runtime["device"]))
    dataset = dataset_from_config(config)
    chosen = None
    for fold_id, _fit, _val, test_idx in iter_folds(
        dataset.labels,
        k_folds=int(runtime["k_folds"]),
        val_fraction=float(runtime["val_fraction"]),
        seed=int(runtime["seed"]),
    ):
        if fold_id == fold:
            chosen = test_idx
            break
    if chosen is None:
        raise ValueError(f"Fold {fold} is outside 1..{runtime['k_folds']}.")

    model = load_checkpoint(checkpoint, config, device)
    loader = make_loader(
        dataset,
        chosen,
        batch_size=int(config["optim"]["batch_size"]),
        num_workers=int(runtime.get("num_workers", 0)),
        balanced=False,
        device=device,
    )
    threshold = float(config["evaluation"]["threshold"])
    scored = collect_scores(
        model,
        loader,
        device,
        binary_logits_loss().to(device),
        threshold,
    )
    report = metric_report(scored["labels"], scored["scores"], threshold)
    report["loss"] = float(scored["loss"])
    report["fold"] = fold
    report["n_test"] = int(chosen.size)
    _log_if_requested(logdir, f"fold_{fold:02d}", scored, threshold, step=fold)
    return report


def evaluate_directories(
    config: dict[str, Any],
    checkpoint: Path,
    transit_dirs: list[Path],
    non_transit_dirs: list[Path],
    *,
    device_name: Optional[str] = None,
    logdir: Optional[Path] = None,
) -> dict[str, Any]:
    device = resolve_device(device_name or str(config["runtime"]["device"]))
    dataset = LightCurveDataset(transit_dirs, non_transit_dirs)
    expected = int(config["model"]["input_length"])
    if dataset.seq_len != expected:
        raise ValueError(f"Sample length {dataset.seq_len} does not match model.input_length {expected}.")

    model = load_checkpoint(checkpoint, config, device)
    loader = make_loader(
        dataset,
        np.arange(len(dataset)),
        batch_size=int(config["optim"]["batch_size"]),
        num_workers=int(config["runtime"].get("num_workers", 0)),
        balanced=False,
        device=device,
    )
    threshold = float(config["evaluation"]["threshold"])
    scored = collect_scores(
        model,
        loader,
        device,
        binary_logits_loss().to(device),
        threshold,
    )
    report = metric_report(scored["labels"], scored["scores"], threshold)
    report["loss"] = float(scored["loss"])
    _log_if_requested(logdir, "heldout", scored, threshold, step=0)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TransitNet on folded light curves.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=None, help="1-based cross-validation fold to score.")
    parser.add_argument("--transit-dir", type=Path, action="append", default=None)
    parser.add_argument("--non-transit-dir", type=Path, action="append", default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    parser.add_argument(
        "--logdir",
        type=Path,
        default=None,
        help="Optional TensorBoard directory for the ROC, PR, and confusion-matrix figures.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    directory_mode = args.transit_dir is not None or args.non_transit_dir is not None
    if directory_mode:
        if not args.transit_dir or not args.non_transit_dir:
            raise SystemExit("Directory evaluation needs both --transit-dir and --non-transit-dir.")
        report = evaluate_directories(
            config,
            args.checkpoint,
            args.transit_dir,
            args.non_transit_dir,
            device_name=args.device,
            logdir=args.logdir,
        )
    else:
        fold = 1 if args.fold is None else args.fold
        report = evaluate_split(
            config,
            args.checkpoint,
            fold=fold,
            device_name=args.device,
            logdir=args.logdir,
        )

    _print_report(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
