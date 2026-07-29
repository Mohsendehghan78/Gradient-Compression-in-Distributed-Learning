from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset

from .compressors import build_compressor
from .data import build_worker_loaders
from .models import SimpleCNN, count_parameters
from .trainer import train
from .utils import set_seed


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    label: str
    compressor: str
    workers: int
    error_feedback: bool = True


@dataclass
class RunSettings:
    epochs: int = 10
    global_batch: int = 384
    learning_rate: float = 1e-3
    partition: str = "iid"
    dirichlet_alpha: float = 0.5
    augment: bool = False
    dataloader_workers: int = 0
    verbose: bool = True


CORE_PRESET: List[ExperimentConfig] = [
    ExperimentConfig("centralized", "Centralized SGD (1 node)", "identity", 1, False),
    ExperimentConfig("distributed_fp32", "Distributed FP32 (no compression)", "identity", 3, False),
    ExperimentConfig("quantize_8bit", "Quantization 8-bit + EF", "quant:8", 3, True),
    ExperimentConfig("topk_10pct", "Top-K 10% + EF", "topk:0.1", 3, True),
]

EXTENDED_PRESET: List[ExperimentConfig] = CORE_PRESET + [
    ExperimentConfig("quantize_4bit", "Quantization 4-bit + EF", "quant:4", 3, True),
    ExperimentConfig("quantize_4bit_sr", "Quantization 4-bit stochastic + EF", "quant:4:stochastic", 3, True),
    ExperimentConfig("quantize_8bit_noef", "Quantization 8-bit without EF", "quant:8", 3, False),
    ExperimentConfig("topk_1pct", "Top-K 1% + EF", "topk:0.01", 3, True),
    ExperimentConfig("topk_10pct_noef", "Top-K 10% without EF", "topk:0.1", 3, False),
    ExperimentConfig("randomk_10pct", "Random-K 10% + EF", "randomk:0.1", 3, True),
    ExperimentConfig("sign_1bit", "Scaled sign 1-bit + EF", "sign", 3, True),
]

PRESETS: Dict[str, List[ExperimentConfig]] = {
    "core": CORE_PRESET,
    "full": EXTENDED_PRESET,
}


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def environment_metadata(device: torch.device) -> Dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "git_revision": git_revision(),
    }


def run_config(
    config: ExperimentConfig,
    settings: RunSettings,
    trainset: Dataset,
    test_loader: DataLoader,
    device: torch.device,
    seed: int,
) -> Dict[str, object]:
    workers = max(1, config.workers)
    per_worker_batch = settings.global_batch // workers

    set_seed(seed)
    worker_loaders = build_worker_loaders(
        trainset,
        num_workers=workers,
        per_worker_batch_size=per_worker_batch,
        seed=seed,
        partition=settings.partition if workers > 1 else "iid",
        dirichlet_alpha=settings.dirichlet_alpha,
        dataloader_workers=settings.dataloader_workers,
    )

    model = SimpleCNN().to(device)
    result = train(
        model=model,
        worker_loaders=worker_loaders,
        test_loader=test_loader,
        compressor=build_compressor(config.compressor),
        device=device,
        epochs=settings.epochs,
        learning_rate=settings.learning_rate,
        error_feedback=config.error_feedback,
        name=config.name,
        label=config.label,
        verbose=settings.verbose,
    )

    payload = result.to_dict()
    payload["seed"] = seed
    payload["experiment"] = asdict(config)
    payload["config"].update(
        {
            "global_batch_size": settings.global_batch,
            "partition": settings.partition if workers > 1 else "centralized",
            "augment": settings.augment,
            "num_parameters": count_parameters(model),
        }
    )
    return payload


def save_run(payload: Dict[str, object], raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{payload['name']}_seed{payload['seed']}.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return path


def collect_runs(raw_dir: Path) -> List[Dict[str, object]]:
    runs = []
    for path in sorted(raw_dir.glob("*.json")):
        with path.open(encoding="utf-8") as handle:
            runs.append(json.load(handle))
    return runs


def write_bundle(
    runs: List[Dict[str, object]],
    arguments: Dict[str, object],
    device: torch.device,
    output_path: Path,
) -> Path:
    bundle = {
        "arguments": arguments,
        "environment": environment_metadata(device),
        "runs": runs,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(bundle, handle, indent=2)
    return output_path
