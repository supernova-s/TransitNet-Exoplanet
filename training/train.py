"""K-fold training for TransitNet.

Run from the repository root:

    python -m training.train --config configs/default.yaml

The split matches the training run that produced the original checkpoints:

1. Shuffle all folded samples with ``KFold(k_folds, shuffle=True, random_state=seed)``.
2. Hold out ``val_fraction`` of each training pool (default 0.2) with a
   stratified split when both classes have at least two samples.
   The stratified split seed is ``seed + fold``.
3. Draw class-balanced minibatches with replacement on the fit and validation
   sets. Early stopping watches validation accuracy on that balanced draw.
4. Each epoch also records test loss on the current weights. That curve is not
   used for early stopping. After each fold, restore the weights with the best
   validation accuracy and score every test sample once (no resampling).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional, TextIO

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from evaluation.tensorboard_log import cv_mean_metrics, log_cv_mean, log_epoch, log_test, open_writer
from models.transitnet import TransitNet, build_transitnet
from training.dataset import LightCurveDataset
from training.losses import binary_logits_loss

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Trainer:
    """Cross-validation trainer for folded light curves.

    ``run`` writes one ``<timestamp>_cv`` directory. The class also holds the
    split, loader, and scoring helpers used by evaluation.
    """

    def __init__(self, config: dict[str, Any], output_dir: Path, *, folds: Optional[int] = None) -> None:
        self.config = config
        self.output_dir = Path(output_dir)
        self.folds = folds

    class _Tee:
        """Write to the original stream and a log file. ``isatty`` follows the original stream."""

        def __init__(self, primary: TextIO, secondary: TextIO) -> None:
            self.primary = primary
            self.secondary = secondary

        def write(self, data: str) -> int:
            self.primary.write(data)
            self.secondary.write(data)
            return len(data)

        def flush(self) -> None:
            self.primary.flush()
            self.secondary.flush()

        def isatty(self) -> bool:
            return bool(getattr(self.primary, "isatty", lambda: False)())

        def __getattr__(self, name: str) -> Any:
            return getattr(self.primary, name)

    class _LogFriendlyBar(tqdm):
        """tqdm bar that also prints a newline when stdout is not a terminal.

        A captured training log keeps ``\\r`` updates on one line, so each refresh
        is written again as its own line. An interactive terminal keeps the
        usual single-line bar.
        """

        def display(self, msg=None, pos=None):
            super().display(msg, pos)
            if not getattr(self.fp, "isatty", lambda: False)():
                self.fp.write("\n")
                self.fp.flush()

    @staticmethod
    @contextmanager
    def _tee_stdio(path: Path) -> Iterator[None]:
        """Copy stdout and stderr into ``path`` for the duration of the block."""
        handle = path.open("w", encoding="utf-8")
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = Trainer._Tee(old_out, handle)
        sys.stderr = Trainer._Tee(old_err, handle)
        try:
            yield
        finally:
            sys.stdout = old_out
            sys.stderr = old_err
            handle.close()

    @staticmethod
    def load_config(path: Path) -> dict[str, Any]:
        with Path(path).expanduser().resolve().open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        if not isinstance(config, dict):
            raise ValueError(f"{path} must contain a YAML mapping.")
        return config

    @staticmethod
    def set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    @staticmethod
    def resolve_device(name: str) -> torch.device:
        if name == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        if name.startswith("cuda") and not torch.cuda.is_available():
            print(f"CUDA is unavailable. Using CPU instead of {name}.")
            return torch.device("cpu")
        return torch.device(name)

    @staticmethod
    def dataset_from_config(config: dict[str, Any]) -> LightCurveDataset:
        dataset_cfg = config["dataset"]
        return LightCurveDataset(dataset_cfg["transit"], dataset_cfg["non_transit"])

    @staticmethod
    def iter_folds(
        labels: torch.Tensor,
        *,
        k_folds: int,
        val_fraction: float,
        seed: int,
    ):
        """Yield ``(fold, fit_idx, val_idx, test_idx)`` with the original split."""
        if not 0.0 < val_fraction < 1.0:
            raise ValueError("val_fraction must be between 0 and 1.")
        if k_folds < 2:
            raise ValueError("k_folds must be at least 2.")

        indices = np.arange(len(labels))
        splitter = KFold(n_splits=k_folds, shuffle=True, random_state=seed)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(indices), start=1):
            y_train = labels[torch.from_numpy(train_idx)].long().cpu().numpy()
            counts = np.bincount(y_train, minlength=2)
            stratify = y_train if int(counts[0]) >= 2 and int(counts[1]) >= 2 else None
            try:
                fit_idx, val_idx = train_test_split(
                    train_idx,
                    test_size=val_fraction,
                    stratify=stratify,
                    random_state=seed + fold,
                    shuffle=True,
                )
            except ValueError:
                fit_idx, val_idx = train_test_split(
                    train_idx,
                    test_size=val_fraction,
                    random_state=seed + fold,
                    shuffle=True,
                )
            yield fold, np.asarray(fit_idx), np.asarray(val_idx), np.asarray(test_idx)

    @staticmethod
    def make_loader(
        dataset: LightCurveDataset,
        indices: np.ndarray,
        *,
        batch_size: int,
        num_workers: int,
        balanced: bool,
        device: torch.device,
    ) -> DataLoader:
        subset = Subset(dataset, indices.tolist())
        kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "drop_last": False,
        }
        if device.type == "cuda":
            kwargs["pin_memory"] = True
        if num_workers > 0:
            kwargs["persistent_workers"] = True
        if balanced:
            kwargs["sampler"] = dataset.class_balanced_sampler(indices)
        else:
            kwargs["shuffle"] = False
        return DataLoader(subset, **kwargs)

    @staticmethod
    def _open_bar(total: int, desc: str) -> _LogFriendlyBar:
        """Batch progress bar. It is drawn at 0 before the first sample is read."""
        interactive = bool(getattr(sys.stdout, "isatty", lambda: False)())
        return Trainer._LogFriendlyBar(
            total=total,
            desc=desc,
            unit="batch",
            leave=False,
            dynamic_ncols=interactive,
            ascii=not interactive,
            disable=False,
            file=sys.stdout,
            mininterval=0.3 if interactive else 2.0,
        )

    def _run_epoch(
        self,
        model: nn.Module,
        loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        progress_desc: str,
    ) -> float:
        model.train()
        total_loss = 0.0
        total_count = 0
        bar = self._open_bar(len(loader), progress_desc)
        try:
            for data, targets in loader:
                data = data.to(device=self.device, dtype=torch.float32)
                targets = targets.to(device=self.device, dtype=torch.float32).view(-1, 1)
                logits = model(data).view(-1, 1)
                loss = criterion(logits, targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                batch = int(targets.shape[0])
                total_loss += float(loss.item()) * batch
                total_count += batch
                bar.update(1)
                bar.set_postfix(loss=f"{total_loss / total_count:.4f}")
        finally:
            bar.close()
        if total_count == 0:
            raise RuntimeError("A data loader produced zero samples.")
        return total_loss / total_count

    @staticmethod
    @torch.no_grad()
    def collect_scores(
        model: nn.Module,
        loader: DataLoader,
        device: torch.device,
        criterion: Optional[nn.Module] = None,
        threshold: float = 0.5,
        *,
        progress_desc: Optional[str] = None,
        keep_arrays: bool = True,
    ) -> dict[str, Any]:
        """Score every batch currently drawn by ``loader``.

        Loss and accuracy come from the same draw. A class-balanced loader therefore
        reports metrics on one resampled pass, which is what early stopping uses.
        ``keep_arrays`` stores ``labels``, ``scores``, and ``logits``. Epoch-wise
        test loss sets it false so the curve does not retain every score vector.
        """
        model.eval()
        total_loss = 0.0
        total = 0
        correct = 0
        scores: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        logits_out: list[np.ndarray] = []
        bar = Trainer._open_bar(len(loader), progress_desc) if progress_desc else None
        try:
            for data, targets in loader:
                data = data.to(device=device, dtype=torch.float32)
                targets_long = targets.to(device=device).view(-1).long()
                logits = model(data).view(-1, 1)
                if criterion is not None:
                    loss = criterion(logits, targets_long.float().view(-1, 1))
                    total_loss += float(loss.item()) * int(targets_long.numel())
                probabilities = torch.sigmoid(logits.view(-1))
                predictions = (probabilities >= threshold).long()
                total += int(targets_long.numel())
                correct += int((predictions == targets_long).sum().item())
                if keep_arrays:
                    scores.append(probabilities.detach().cpu().numpy())
                    labels.append(targets_long.detach().cpu().numpy())
                    logits_out.append(logits.view(-1).detach().cpu().numpy())
                if bar is not None:
                    bar.update(1)
                    postfix: dict[str, str] = {"acc": f"{correct / total:.4f}"}
                    if criterion is not None:
                        postfix["loss"] = f"{total_loss / total:.4f}"
                    bar.set_postfix(postfix)
        finally:
            if bar is not None:
                bar.close()
        if total == 0:
            raise RuntimeError("A data loader produced zero samples.")
        result: dict[str, Any] = {
            "loss": (total_loss / total) if criterion is not None else None,
            "accuracy": correct / total,
        }
        if keep_arrays:
            result["scores"] = np.concatenate(scores)
            result["labels"] = np.concatenate(labels)
            result["logits"] = np.concatenate(logits_out)
        return result

    def _train_one_fold(
        self,
        model: TransitNet,
        fit_idx: np.ndarray,
        val_idx: np.ndarray,
        test_idx: np.ndarray,
        *,
        fold_dir: Path,
        fold: int,
        writer: Any = None,
    ) -> dict[str, Any]:
        runtime = self.config["runtime"]
        optim_cfg = self.config["optim"]
        epochs = int(runtime["epochs"])
        batch_size = int(optim_cfg["batch_size"])
        num_workers = int(runtime.get("num_workers", 0))
        patience = int(runtime["early_stopping_patience"])
        min_delta = float(runtime["early_stopping_min_delta"])
        threshold = float(self.config["evaluation"]["threshold"])
        dataset = self.dataset

        train_loader = self.make_loader(
            dataset, fit_idx, batch_size=batch_size, num_workers=num_workers, balanced=True, device=self.device
        )
        val_loader = self.make_loader(
            dataset, val_idx, batch_size=batch_size, num_workers=num_workers, balanced=True, device=self.device
        )
        test_loader = self.make_loader(
            dataset, test_idx, batch_size=batch_size, num_workers=num_workers, balanced=False, device=self.device
        )
        criterion = binary_logits_loss().to(self.device)
        if str(optim_cfg["name"]).lower() != "adamw":
            raise ValueError("The original run uses AdamW. Set optim.name to AdamW.")
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(optim_cfg["learning_rate"]),
            weight_decay=float(optim_cfg["weight_decay"]),
        )

        best_accuracy = -1.0
        best_state: Optional[dict[str, torch.Tensor]] = None
        stale_epochs = 0
        history: list[dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            train_loss = self._run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                progress_desc=f"fold {fold:02d}  {epoch:02d}/{epochs:02d} train",
            )
            validation = self.collect_scores(
                model,
                val_loader,
                self.device,
                criterion,
                threshold,
                progress_desc=f"fold {fold:02d}  {epoch:02d}/{epochs:02d} val",
            )
            val_loss = float(validation["loss"])
            val_accuracy = float(validation["accuracy"])
            tested = self.collect_scores(
                model,
                test_loader,
                self.device,
                criterion,
                threshold,
                progress_desc=f"fold {fold:02d}  {epoch:02d}/{epochs:02d} test",
                keep_arrays=False,
            )
            test_loss = float(tested["loss"])
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "test_loss": test_loss,
                    "val_accuracy": val_accuracy,
                }
            )
            print(
                f"  epoch {epoch:02d}/{epochs:02d}  "
                f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                f"test_loss={test_loss:.4f}  val_acc={val_accuracy:.4f}"
            )
            if writer is not None:
                log_epoch(
                    writer,
                    fold,
                    epoch,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    test_loss=test_loss,
                    val_accuracy=val_accuracy,
                )

            if best_state is None or val_accuracy - best_accuracy >= min_delta:
                best_accuracy = val_accuracy
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    print(f"  early stopping at epoch {epoch}")
                    break

        if best_state is None:
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        model.load_state_dict(best_state)
        fold_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = fold_dir / "checkpoint.pt"
        torch.save(
            {
                "state_dict": best_state,
                "model": self.config["model"],
                "best_val_accuracy": best_accuracy,
                "threshold": threshold,
            },
            checkpoint_path,
        )
        with (fold_dir / "history.csv").open("w", encoding="utf-8", newline="") as handle:
            table = csv.DictWriter(
                handle,
                fieldnames=["epoch", "train_loss", "val_loss", "test_loss", "val_accuracy"],
            )
            table.writeheader()
            table.writerows(history)

        return {
            "best_val_accuracy": best_accuracy,
            "epochs_ran": len(history),
            "checkpoint": str(checkpoint_path),
        }

    def _train_folds(self, run_dir: Path, writer: Any, fold_records: list[dict[str, Any]]) -> None:
        runtime = self.config["runtime"]
        seed = int(runtime["seed"])
        k_folds = int(runtime["k_folds"])
        if self.folds is not None and not 1 <= self.folds <= k_folds:
            raise ValueError(f"--folds must be between 1 and k_folds ({k_folds}).")
        dataset = self.dataset
        for fold, fit_idx, val_idx, test_idx in self.iter_folds(
            dataset.labels,
            k_folds=k_folds,
            val_fraction=float(runtime["val_fraction"]),
            seed=seed,
        ):
            if self.folds is not None and fold > self.folds:
                break
            print(f"Fold {fold:02d}  fit={fit_idx.size}  val={val_idx.size}  test={test_idx.size}")
            fold_dir = run_dir / f"fold{fold:02d}"
            model = build_transitnet(self.config["model"]).to(self.device)
            record = self._train_one_fold(
                model,
                fit_idx,
                val_idx,
                test_idx,
                fold_dir=fold_dir,
                fold=fold,
                writer=writer,
            )
            test_loader = self.make_loader(
                dataset,
                test_idx,
                batch_size=int(self.config["optim"]["batch_size"]),
                num_workers=int(runtime.get("num_workers", 0)),
                balanced=False,
                device=self.device,
            )
            threshold = float(self.config["evaluation"]["threshold"])
            held_out = self.collect_scores(
                model,
                test_loader,
                self.device,
                binary_logits_loss().to(self.device),
                threshold,
                progress_desc=f"fold {fold:02d} test",
            )
            from evaluation.evaluate import metric_report

            report = metric_report(held_out["labels"], held_out["scores"], threshold)
            report["loss"] = float(held_out["loss"])
            np.savez_compressed(
                fold_dir / "scores.npz",
                labels=np.asarray(held_out["labels"], dtype=np.int64),
                scores=np.asarray(held_out["scores"], dtype=np.float32),
                logits=np.asarray(held_out["logits"], dtype=np.float32),
            )
            log_test(
                writer,
                f"fold_{fold:02d}",
                labels=held_out["labels"],
                scores=held_out["scores"],
                threshold=threshold,
                loss=report["loss"],
                step=fold,
            )
            record.update(
                {
                    "fold": fold,
                    "n_fit": int(fit_idx.size),
                    "n_val": int(val_idx.size),
                    "n_test": int(test_idx.size),
                    "test": report,
                }
            )
            fold_records.append(record)
            print(
                f"  test loss={report['loss']:.4f}  accuracy={report['accuracy']:.4f}  "
                f"recall={report['recall_transit']:.4f}  roc_auc={report['roc_auc']}"
            )
            n_parameters = sum(parameter.numel() for parameter in model.parameters())
            finished = [item["test"] for item in fold_records]
            print(log_cv_mean(writer, finished, n_parameters=n_parameters, step=len(finished)))
            with (run_dir / "splits.json").open("w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "seed": seed,
                        "k_folds": int(runtime["k_folds"]),
                        "val_fraction": float(runtime["val_fraction"]),
                        "folds": [
                            {
                                "fold": item["fold"],
                                "n_fit": item["n_fit"],
                                "n_val": item["n_val"],
                                "n_test": item["n_test"],
                            }
                            for item in fold_records
                        ],
                    },
                    handle,
                    indent=2,
                )

    def run(self) -> Path:
        runtime = self.config["runtime"]
        seed = int(runtime["seed"])
        self.set_seed(seed)
        self.device = self.resolve_device(str(runtime["device"]))
        self.dataset = self.dataset_from_config(self.config)
        expected = int(self.config["model"]["input_length"])
        if self.dataset.seq_len != expected:
            raise ValueError(
                f"Folded curves have length {self.dataset.seq_len}, but model.input_length is {expected}."
            )

        stamp = datetime.now().strftime("%Y%m%d%H%M%S")
        run_dir = self.output_dir / f"{stamp}_cv"
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "config.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self.config, handle, sort_keys=False)

        log_dir = run_dir / "tensorboard"
        fold_records: list[dict[str, Any]] = []
        mean_metrics: Optional[dict[str, Any]] = None
        n_parameters: Optional[int] = None
        started = time.perf_counter()
        with self._tee_stdio(run_dir / "train.log"):
            print(
                f"Device: {self.device}\n"
                f"Samples: {len(self.dataset)}  transit: {self.dataset.n_transit}  "
                f"non-transit: {self.dataset.n_non_transit}\n"
                f"Length: {self.dataset.seq_len}\n"
                f"Run directory: {run_dir}"
            )
            writer = open_writer(log_dir)
            try:
                self._train_folds(run_dir, writer, fold_records)
                if fold_records:
                    reports = [record["test"] for record in fold_records]
                    mean_metrics = cv_mean_metrics(reports)
                    n_parameters = sum(
                        parameter.numel() for parameter in build_transitnet(self.config["model"]).parameters()
                    )
                    mean_metrics["n_parameters"] = n_parameters
            except Exception:
                traceback.print_exc()
                raise
            finally:
                writer.close()

            summary = {
                "device": str(self.device),
                "n_samples": len(self.dataset),
                "n_transit": self.dataset.n_transit,
                "n_non_transit": self.dataset.n_non_transit,
                "seq_len": self.dataset.seq_len,
                "seconds": time.perf_counter() - started,
                "n_parameters": n_parameters,
                "mean": mean_metrics,
                "folds": fold_records,
            }
            with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2)
            print(f"Finished. Summary: {run_dir / 'summary.json'}")
            print(f"TensorBoard: tensorboard --logdir {run_dir / 'tensorboard'}")
        return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TransitNet with the original cross-validation setup.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default.yaml")
    parser.add_argument("--output-dir", type=Path, default=None, help="Overrides runtime.output_dir.")
    parser.add_argument(
        "--folds",
        type=int,
        default=None,
        help="Train only the first N splits. Default is runtime.k_folds.",
    )
    args = parser.parse_args()

    config = Trainer.load_config(args.config)
    output_dir = args.output_dir or (PROJECT_ROOT / str(config["runtime"].get("output_dir", "runs")))
    Trainer(config, Path(output_dir), folds=args.folds).run()


if __name__ == "__main__":
    main()
