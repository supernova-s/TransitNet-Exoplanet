#!/usr/bin/env python3
"""Check that this machine can run a TransitNet experiment config.

Run from the repository root:

    ./scripts/check_env.sh
    ./scripts/check_env.sh --config configs/default.yaml
    ./scripts/check_env.sh --strict

The default config is ``configs/default.yaml``. Each check is printed with a
one-column text mark: ``✓`` passed, ``!`` warning, ``✗`` failed. The process
exits 0 when there are no failures. ``--json`` keeps the words PASS, WARN, and FAIL.

Warnings cover differences from the paper run and missing local data, so a
fresh clone can confirm the software stack before any sample files are in
place. ``--strict`` turns those warnings into failures: package versions,
hyperparameters, CUDA, dataset files, and the batch-size memory estimate.

``--json`` prints a machine-readable report instead of the text table.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Optional, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Minimum versions from requirements.txt. Paper pins are the versions named
# in the README for the original training runs.
MINIMUM_PACKAGES = {
    "numpy": ((1, 24), "numpy"),
    "PyYAML": ((6, 0), "yaml"),
    "scikit-learn": ((1, 3), "sklearn"),
    "torch": ((2, 1), "torch"),
    "tqdm": ((4, 66), "tqdm"),
    "matplotlib": ((3, 7), "matplotlib"),
    "scipy": ((1, 11), "scipy"),
    "tensorboard": ((2, 14), "tensorboard"),
}
# (distribution, paper version, match). "prefix" accepts 1.24.x / 2.1.0+cuXXX.
# scikit-learn and tqdm were only bounded from below in the paper environment.
PAPER_PACKAGES = {
    "numpy": ("1.24", "prefix"),
    "PyYAML": ("6.0", "prefix"),
    "torch": ("2.1.0", "prefix"),
    "scikit-learn": ("1.3", "minimum"),
    "tqdm": ("4.66", "minimum"),
}
PAPER_PYTHON = (3, 9)

# Scientific settings of the original run. Device, worker count, paths, and
# the output directory are local and are checked for usability instead.
PAPER_RUNTIME = {
    "seed": 42,
    "epochs": 30,
    "k_folds": 5,
    "val_fraction": 0.2,
    "early_stopping_patience": 5,
    "early_stopping_min_delta": 0.001,
}
PAPER_MODEL = {
    "input_length": 4096,
    "att_channels": 16,
    "att_num_heads": 8,
    "dropout": 0.08,
    "attention_dropout": 0.05,
    "output_classes": 1,
    "fully_conv": [128, 64, 32, 16, 8],
    "channels_in": [1, 16, 32, 64, 128],
    "channels_out": [16, 32, 64, 128, 256],
}
PAPER_OPTIM = {
    "name": "AdamW",
    "learning_rate": 8.0e-4,
    "weight_decay": 1.0e-6,
    "batch_size": 3072,
}
PAPER_THRESHOLD = 0.5

REQUIRED_SECTIONS = ("runtime", "dataset", "model", "optim", "evaluation")

# Text marks from the monospace font, each one column wide.
# The emoji forms use a different font and a different width.
STATUS_MARK = {
    "PASS": "✓",
    "FAIL": "✗",
    "WARN": "!",
}


class Check:
    def __init__(self, name: str, status: str, detail: str, *, strict_fail: bool = False) -> None:
        if status not in ("PASS", "WARN", "FAIL"):
            raise ValueError(status)
        self.name = name
        self.status = status
        self.detail = detail
        self.strict_fail = strict_fail

    def apply_strict(self, strict: bool) -> None:
        if strict and self.strict_fail and self.status == "WARN":
            self.status = "FAIL"

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "detail": self.detail}


def parse_version(text: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in text.split("."):
        digits = []
        for char in chunk:
            if char.isdigit():
                digits.append(char)
            else:
                break
        if not digits:
            break
        parts.append(int("".join(digits)))
    return tuple(parts)


def version_at_least(found: str, minimum: tuple[int, ...]) -> bool:
    current = parse_version(found)
    width = max(len(current), len(minimum))
    padded_current = current + (0,) * (width - len(current))
    padded_minimum = minimum + (0,) * (width - len(minimum))
    return padded_current >= padded_minimum


def paper_version_ok(found: str, paper: str, match: str) -> bool:
    if match == "minimum":
        return version_at_least(found, parse_version(paper))
    return parse_version(found)[: len(parse_version(paper))] == parse_version(paper)


def distribution_version(dist_name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a YAML mapping.")
    return payload


def values_match(found: Any, expected: Any) -> bool:
    if isinstance(expected, float):
        try:
            return abs(float(found) - expected) <= 1e-12 * max(1.0, abs(expected))
        except (TypeError, ValueError):
            return False
    if isinstance(expected, list):
        if isinstance(found, tuple):
            found = list(found)
        return found == expected
    return found == expected


def resolve_from_cwd(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def sample_paths(files: Sequence[Path], count: int) -> list[Path]:
    if count <= 0 or not files:
        return []
    if len(files) <= count:
        return list(files)
    if count == 1:
        return [files[0]]
    picked: list[Path] = []
    seen: set[int] = set()
    for index in range(count):
        position = round(index * (len(files) - 1) / (count - 1))
        if position not in seen:
            seen.add(position)
            picked.append(files[position])
    return picked


def check_python() -> Check:
    found = sys.version.split()[0]
    if sys.version_info < (3, 9):
        return Check(
            "Python",
            "FAIL",
            f"{found} is older than 3.9, which this code requires. Paper runs used Python 3.9.",
        )
    if sys.version_info[:2] != PAPER_PYTHON:
        return Check(
            "Python",
            "WARN",
            f"{found} can run the code. Paper runs used Python {PAPER_PYTHON[0]}.{PAPER_PYTHON[1]}.",
            strict_fail=True,
        )
    return Check("Python", "PASS", f"{found}, matching the paper runs.")


def check_requirements_file() -> list[Check]:
    path = REPO_ROOT / "requirements.txt"
    if not path.is_file():
        return [Check("requirements.txt", "FAIL", f"Missing {path}.")]
    listed: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.split("#", 1)[0].strip()
        if not entry:
            continue
        name = entry.split(">", 1)[0].split("=", 1)[0].split("<", 1)[0].strip()
        listed[name] = entry
    missing = [name for name in MINIMUM_PACKAGES if name not in listed]
    if missing:
        return [Check("requirements.txt", "FAIL", "Missing pins: " + ", ".join(missing) + ".")]
    return [Check("requirements.txt", "PASS", "Lists " + ", ".join(MINIMUM_PACKAGES) + ".")]


def check_packages() -> tuple[list[Check], dict[str, Any]]:
    checks: list[Check] = []
    modules: dict[str, Any] = {}
    for dist_name, (minimum, import_name) in MINIMUM_PACKAGES.items():
        try:
            modules[import_name] = importlib.import_module(import_name)
        except ImportError:
            checks.append(
                Check(
                    dist_name,
                    "FAIL",
                    f"Not importable as {import_name}. Install with: pip install -r requirements.txt",
                )
            )
            continue
        found = distribution_version(dist_name)
        if found is None:
            checks.append(Check(dist_name, "FAIL", f"Imported {import_name}, but its package version is unknown."))
            continue
        if not version_at_least(found, minimum):
            minimum_text = ".".join(str(part) for part in minimum)
            checks.append(Check(dist_name, "FAIL", f"{found} is older than the required {minimum_text}."))
            continue
        paper_pin = PAPER_PACKAGES.get(dist_name)
        if paper_pin is None:
            checks.append(Check(dist_name, "PASS", found))
            continue
        paper, match = paper_pin
        if not paper_version_ok(found, paper, match):
            checks.append(
                Check(
                    dist_name,
                    "WARN",
                    f"{found} meets the minimum. Paper runs used {paper}.",
                    strict_fail=True,
                )
            )
        else:
            checks.append(Check(dist_name, "PASS", found))
    return checks, modules


def check_working_directory() -> Check:
    if Path.cwd().resolve() == REPO_ROOT:
        return Check("Working directory", "PASS", str(REPO_ROOT))
    return Check(
        "Working directory",
        "WARN",
        f"Commands in the README assume the repository root ({REPO_ROOT}). Current directory is {Path.cwd()}.",
        strict_fail=True,
    )


def check_config_shape(config: dict[str, Any], config_path: Path) -> list[Check]:
    checks: list[Check] = []
    missing = [key for key in REQUIRED_SECTIONS if not isinstance(config.get(key), dict)]
    if missing:
        checks.append(Check("Config sections", "FAIL", f"{config_path.name} is missing: " + ", ".join(missing) + "."))
        return checks
    dataset = config["dataset"]
    for key in ("transit", "non_transit"):
        value = dataset.get(key)
        if isinstance(value, (str, Path)):
            continue
        if isinstance(value, list) and value and all(isinstance(item, str) for item in value):
            continue
        checks.append(Check("Config sections", "FAIL", f"dataset.{key} must be a path or a list of paths."))
        return checks
    checks.append(Check("Config sections", "PASS", config_path.name + " has the sections the trainer reads."))
    return checks


def check_original_values(config: dict[str, Any]) -> list[Check]:
    checks: list[Check] = []
    groups = (
        ("runtime", PAPER_RUNTIME),
        ("model", PAPER_MODEL),
        ("optim", PAPER_OPTIM),
    )
    drifted: list[str] = []
    for section, expected in groups:
        found = config.get(section)
        if not isinstance(found, dict):
            continue
        for key, paper_value in expected.items():
            if key not in found or not values_match(found[key], paper_value):
                drifted.append(f"{section}.{key}={found.get(key)!r} (paper {paper_value!r})")
    threshold = config.get("evaluation", {}).get("threshold") if isinstance(config.get("evaluation"), dict) else None
    if not values_match(threshold, PAPER_THRESHOLD):
        drifted.append(f"evaluation.threshold={threshold!r} (paper {PAPER_THRESHOLD!r})")
    if drifted:
        checks.append(
            Check(
                "Paper hyperparameters",
                "WARN",
                "Differ from the original run: " + "; ".join(drifted) + ".",
                strict_fail=True,
            )
        )
    else:
        checks.append(
            Check(
                "Paper hyperparameters",
                "PASS",
                "Model, optimizer, schedule, and threshold match the original run.",
            )
        )
    return checks


def check_device(config: dict[str, Any], torch_module: Any) -> list[Check]:
    runtime = config.get("runtime")
    if not isinstance(runtime, dict) or "device" not in runtime:
        return [Check("Device", "FAIL", "runtime.device is missing.")]
    requested = str(runtime["device"])
    cuda = bool(torch_module.cuda.is_available())
    if requested == "auto":
        if cuda:
            return [Check("Device", "PASS", _cuda_summary(torch_module) + ". Config asks for auto.")]
        return [
            Check(
                "Device",
                "WARN",
                "CUDA is not available, so training will use the CPU. The paper batch size assumes a large GPU.",
                strict_fail=True,
            )
        ]
    if requested.startswith("cuda"):
        if not cuda:
            return [
                Check(
                    "Device",
                    "FAIL",
                    f"Config requests {requested}, but torch.cuda.is_available() is false. "
                    "The trainer would fall back to CPU and would not repeat that run.",
                )
            ]
        index = 0
        if ":" in requested:
            index = int(requested.split(":", 1)[1])
        count = torch_module.cuda.device_count()
        if index >= count:
            return [Check("Device", "FAIL", f"Config requests {requested}, but only {count} CUDA device(s) are visible.")]
        return [Check("Device", "PASS", _cuda_summary(torch_module, index) + f". Config requests {requested}.")]
    if requested == "cpu":
        return [
            Check(
                "Device",
                "WARN",
                "Config forces CPU. That run will not match the paper GPU training trajectory.",
                strict_fail=True,
            )
        ]
    return [Check("Device", "FAIL", f"Unsupported runtime.device {requested!r}. Use auto, cpu, or cuda.")]


def _cuda_index(device: Any) -> int:
    index = getattr(device, "index", None)
    if index is None:
        return 0
    return int(index)


def _cuda_summary(torch_module: Any, index: int = 0) -> str:
    name = torch_module.cuda.get_device_name(index)
    free, total = torch_module.cuda.mem_get_info(index)
    cuda_build = torch_module.version.cuda or "unknown"
    return (
        f"{name}, {free / (1024 ** 3):.1f} GiB free / {total / (1024 ** 3):.1f} GiB, "
        f"torch CUDA {cuda_build}"
    )


def check_workers(config: dict[str, Any]) -> Check:
    runtime = config.get("runtime")
    if not isinstance(runtime, dict) or "num_workers" not in runtime:
        return Check("Data loader workers", "FAIL", "runtime.num_workers is missing.")
    workers = runtime["num_workers"]
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 0:
        return Check("Data loader workers", "FAIL", f"runtime.num_workers must be an integer >= 0, got {workers!r}.")
    cpus = os.cpu_count() or 1
    if workers > cpus:
        return Check(
            "Data loader workers",
            "WARN",
            f"num_workers={workers} is above the {cpus} visible CPUs. configs/default.yaml uses 0.",
            strict_fail=True,
        )
    return Check("Data loader workers", "PASS", f"num_workers={workers} ({cpus} CPUs visible).")


def check_output_dir(config: dict[str, Any]) -> Check:
    runtime = config.get("runtime")
    if not isinstance(runtime, dict) or "output_dir" not in runtime:
        return Check("Output directory", "FAIL", "runtime.output_dir is missing.")
    output = resolve_from_cwd(str(runtime["output_dir"]))
    parent = output if output.is_dir() else output.parent
    if not parent.is_dir():
        return Check("Output directory", "FAIL", f"Cannot create {output}; {parent} does not exist.")
    if not os.access(parent, os.W_OK):
        return Check("Output directory", "FAIL", f"{parent} is not writable, so runs cannot be saved to {output}.")
    return Check("Output directory", "PASS", str(output))


def check_datasets(config: dict[str, Any], input_length: Optional[int], sample_count: int) -> list[Check]:
    dataset = config.get("dataset")
    if not isinstance(dataset, dict):
        return []
    checks: list[Check] = []
    import numpy as np

    for label, key in (("transit", "transit"), ("non-transit", "non_transit")):
        raw = dataset.get(key)
        if isinstance(raw, (str, Path)):
            entries = [str(raw)]
        elif isinstance(raw, list):
            entries = [str(item) for item in raw]
        else:
            continue
        files: list[Path] = []
        missing: list[str] = []
        for entry in entries:
            directory = resolve_from_cwd(entry)
            if not directory.is_dir():
                missing.append(str(directory))
                continue
            files.extend(path for path in directory.rglob("*.npz") if path.is_file())
        files = sorted(files)
        if missing:
            checks.append(
                Check(
                    f"{label} data",
                    "WARN",
                    "Directory not found: " + "; ".join(missing) + ". Training cannot start until these paths exist.",
                    strict_fail=True,
                )
            )
            continue
        if not files:
            shown = ", ".join(str(resolve_from_cwd(entry)) for entry in entries)
            checks.append(
                Check(
                    f"{label} data",
                    "WARN",
                    f"No .npz files under {shown}.",
                    strict_fail=True,
                )
            )
            continue
        problems: list[str] = []
        for path in sample_paths(files, sample_count):
            problem = _inspect_flux(path, input_length, np)
            if problem:
                problems.append(problem)
        if problems:
            checks.append(Check(f"{label} data", "FAIL", f"{len(files)} files. " + " ".join(problems)))
        else:
            length_text = f"length {input_length}" if input_length is not None else "a 1D flux vector"
            checks.append(
                Check(
                    f"{label} data",
                    "PASS",
                    f"{len(files)} files; sampled {min(sample_count, len(files))} with {length_text}.",
                )
            )
    return checks


def _inspect_flux(path: Path, input_length: Optional[int], numpy_module: Any) -> Optional[str]:
    try:
        with numpy_module.load(path, allow_pickle=False) as payload:
            if "flux" not in payload.files:
                return f"{path.name} has no flux array."
            flux = numpy_module.asarray(payload["flux"])
    except Exception as exc:
        return f"{path.name} could not be read ({exc.__class__.__name__}: {exc})."
    if flux.ndim != 1:
        return f"{path.name} flux has shape {tuple(flux.shape)}; expected a 1D vector."
    if input_length is not None and int(flux.shape[0]) != int(input_length):
        return f"{path.name} flux length is {flux.shape[0]}; model.input_length is {input_length}."
    if flux.dtype.kind != "f":
        return f"{path.name} flux dtype is {flux.dtype}; expected a floating-point vector."
    return None


def check_optimizer_name(config: dict[str, Any], torch_module: Any) -> Check:
    optim = config.get("optim")
    if not isinstance(optim, dict) or "name" not in optim:
        return Check("Optimizer", "FAIL", "optim.name is missing.")
    name = str(optim["name"])
    if not hasattr(torch_module.optim, name):
        return Check("Optimizer", "FAIL", f"torch.optim has no class named {name!r}.")
    return Check("Optimizer", "PASS", f"torch.optim.{name} is available.")


def check_forward(config: dict[str, Any], torch_module: Any) -> list[Check]:
    model_cfg = config.get("model")
    optim_cfg = config.get("optim")
    runtime = config.get("runtime")
    if not all(isinstance(section, dict) for section in (model_cfg, optim_cfg, runtime)):
        return []
    if "input_length" not in model_cfg or "batch_size" not in optim_cfg:
        return [Check("Forward pass", "FAIL", "model.input_length or optim.batch_size is missing.")]

    from models.transitnet import build_transitnet

    requested = str(runtime.get("device", "auto"))
    if requested.startswith("cuda") and torch_module.cuda.is_available():
        device = torch_module.device(requested)
    elif requested == "cpu":
        device = torch_module.device("cpu")
    elif torch_module.cuda.is_available() and requested == "auto":
        device = torch_module.device("cuda")
    else:
        device = torch_module.device("cpu")

    try:
        model = build_transitnet(model_cfg).to(device)
        length = int(model_cfg["input_length"])
        batch = 2
        features = torch_module.randn(batch, length, device=device)
        logits = model(features)
        if tuple(logits.shape) != (batch, int(model_cfg.get("output_classes", 1))):
            return [Check("Forward pass", "FAIL", f"Logits have shape {tuple(logits.shape)}.")]
        loss = torch_module.nn.functional.binary_cross_entropy_with_logits(
            logits,
            torch_module.zeros_like(logits),
        )
        loss.backward()
    except Exception as exc:
        return [Check("Forward pass", "FAIL", f"{exc.__class__.__name__}: {exc}")]

    checks = [
        Check(
            "Forward pass",
            "PASS",
            f"Built TransitNet and ran one backward step on {device} with batch 2.",
        )
    ]
    if device.type == "cuda":
        checks.append(_check_batch_memory(model, torch_module, device, length, int(optim_cfg["batch_size"])))
    elif int(optim_cfg["batch_size"]) > 256:
        checks.append(
            Check(
                "Batch memory",
                "WARN",
                f"batch_size {optim_cfg['batch_size']} is the paper GPU value. On CPU this will be very slow.",
                strict_fail=True,
            )
        )
    return checks


def _check_batch_memory(model: Any, torch_module: Any, device: Any, length: int, batch_size: int) -> Check:
    """Estimate the configured batch from two small measured steps.

    The estimate scales the measured activation growth. It is a guard against
    an obvious out-of-memory setting, not a guarantee of the full training loop.
    """
    index = _cuda_index(device)
    torch_module.cuda.empty_cache()
    small, large = 2, 4
    try:
        used_small = _peak_bytes(model, torch_module, device, length, small)
        used_large = _peak_bytes(model, torch_module, device, length, large)
        free, _total = torch_module.cuda.mem_get_info(index)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            return Check("Batch memory", "FAIL", f"A probe batch of {large} did not fit on {device}: {exc}")
        return Check("Batch memory", "FAIL", f"{exc.__class__.__name__}: {exc}")
    except Exception as exc:
        return Check("Batch memory", "FAIL", f"{exc.__class__.__name__}: {exc}")
    slope = max(0, used_large - used_small) / (large - small)
    base = used_small - slope * small
    estimated = base + slope * batch_size
    detail = (
        f"Estimated peak for batch_size {batch_size} is {estimated / (1024 ** 3):.2f} GiB; "
        f"{free / (1024 ** 3):.2f} GiB are free now."
    )
    if estimated > free * 0.9:
        return Check(
            "Batch memory",
            "WARN",
            detail + " Lower optim.batch_size before training. That change leaves the paper trajectory.",
            strict_fail=True,
        )
    return Check("Batch memory", "PASS", detail)


def _peak_bytes(model: Any, torch_module: Any, device: Any, length: int, batch: int) -> int:
    model.zero_grad(set_to_none=True)
    torch_module.cuda.empty_cache()
    torch_module.cuda.reset_peak_memory_stats(_cuda_index(device))
    features = torch_module.randn(batch, length, device=device)
    logits = model(features)
    loss = torch_module.nn.functional.binary_cross_entropy_with_logits(logits, torch_module.zeros_like(logits))
    loss.backward()
    peak = int(torch_module.cuda.max_memory_allocated(_cuda_index(device)))
    del features, logits, loss
    return peak


def render_text(checks: Sequence[Check]) -> str:
    lines = [f"{STATUS_MARK[item.status]} {item.name}: {item.detail}" for item in checks]
    counts = {status: sum(item.status == status for item in checks) for status in ("PASS", "WARN", "FAIL")}
    lines.append(
        f"\n{STATUS_MARK['PASS']} {counts['PASS']} passed, "
        f"{STATUS_MARK['WARN']} {counts['WARN']} warnings, "
        f"{STATUS_MARK['FAIL']} {counts['FAIL']} failed."
    )
    return "\n".join(lines)


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check this machine against a TransitNet experiment config.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "default.yaml",
        help="Training YAML. Relative paths inside it are resolved from the current directory. "
        "Default: configs/default.yaml.",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=8,
        help="How many .npz files to open per class when checking flux shape. Default: 8.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on paper-version mismatches, hyperparameter drift, missing data, and a tight GPU memory estimate.",
    )
    parser.add_argument("--json", action="store_true", help="Print the report as JSON.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    warnings.filterwarnings(
        "ignore",
        message=r"The pynvml package is deprecated",
        category=FutureWarning,
    )
    args = parse_args(sys.argv[1:] if argv is None else argv)
    checks: list[Check] = []
    checks.append(check_python())
    checks.extend(check_requirements_file())
    checks.append(check_working_directory())
    package_checks, modules = check_packages()
    checks.extend(package_checks)
    if "torch" in modules:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except Exception as exc:
            checks.append(Check("SummaryWriter", "FAIL", f"torch.utils.tensorboard.SummaryWriter: {exc}"))
        else:
            if SummaryWriter is None:
                checks.append(Check("SummaryWriter", "FAIL", "SummaryWriter did not import."))
            else:
                checks.append(Check("SummaryWriter", "PASS", "torch.utils.tensorboard.SummaryWriter"))

    config: Optional[dict[str, Any]] = None
    config_path = args.config.expanduser()
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    if "yaml" not in modules:
        checks.append(Check("Config", "FAIL", "PyYAML is not installed, so the config was not read."))
    elif not config_path.is_file():
        checks.append(Check("Config", "FAIL", f"Config not found: {config_path}"))
    else:
        try:
            config = load_yaml(config_path)
        except Exception as exc:
            checks.append(Check("Config", "FAIL", f"{config_path}: {exc}"))
        else:
            checks.append(Check("Config", "PASS", str(config_path)))
            checks.extend(check_config_shape(config, config_path))
            checks.extend(check_original_values(config))
            checks.append(check_workers(config))
            checks.append(check_output_dir(config))

    model_cfg = config.get("model") if isinstance(config, dict) and isinstance(config.get("model"), dict) else {}
    input_length = model_cfg.get("input_length")
    if input_length is not None:
        input_length = int(input_length)
    if config is not None and "numpy" in modules:
        checks.extend(check_datasets(config, input_length, args.sample))
    elif config is not None:
        checks.append(Check("Dataset files", "FAIL", "NumPy is not installed, so the .npz files were not inspected."))

    if config is not None and "torch" in modules:
        checks.extend(check_device(config, modules["torch"]))
        checks.append(check_optimizer_name(config, modules["torch"]))
        checks.extend(check_forward(config, modules["torch"]))
    elif config is not None:
        checks.append(Check("Forward pass", "FAIL", "PyTorch is not installed, so the model was not built."))

    for item in checks:
        item.apply_strict(args.strict)

    failed = any(item.status == "FAIL" for item in checks)
    if args.json:
        payload = {
            "ok": not failed,
            "strict": bool(args.strict),
            "config": str(config_path),
            "checks": [item.as_dict() for item in checks],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(render_text(checks))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
