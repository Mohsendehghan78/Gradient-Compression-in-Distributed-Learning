from __future__ import annotations

import time
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .comm import CommunicationLedger
from .compressors import FP32_BYTES, Compressor, WorkerCompressor


@dataclass
class TrainingResult:
    name: str
    label: str
    history: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    ledger: CommunicationLedger = field(default_factory=CommunicationLedger)
    compute_seconds: float = 0.0
    final_test_accuracy: float = 0.0
    best_test_accuracy: float = 0.0
    config: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "label": self.label,
            "final_test_accuracy": self.final_test_accuracy,
            "best_test_accuracy": self.best_test_accuracy,
            "compute_seconds": self.compute_seconds,
            "uplink_mb": self.ledger.uplink_mb,
            "downlink_mb": self.ledger.downlink_mb,
            "uncompressed_uplink_mb": self.ledger.uncompressed_uplink_mb,
            "compression_ratio": self.ledger.compression_ratio,
            "history": {k: list(v) for k, v in self.history.items()},
            "config": dict(self.config),
        }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * labels.size(0)
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += labels.size(0)
    return running_loss / total, 100.0 * correct / total


def _run_epoch(
    model: nn.Module,
    params: List[torch.nn.Parameter],
    worker_loaders: List[DataLoader],
    worker_compressors: List[WorkerCompressor],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    ledger: CommunicationLedger,
    model_bytes: int,
    record_communication: bool,
) -> tuple[float, float]:
    model.train()
    iterators = [iter(loader) for loader in worker_loaders]
    steps = min(len(loader) for loader in worker_loaders)
    num_workers = len(worker_loaders)

    running_loss = 0.0
    correct = 0
    total = 0
    aggregate = [torch.zeros_like(p) for p in params]

    for _ in range(steps):
        for buffer in aggregate:
            buffer.zero_()

        for worker_id in range(num_workers):
            inputs, labels = next(iterators[worker_id])
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()

            for index, param in enumerate(params):
                if param.grad is None:
                    continue
                decoded, nbytes = worker_compressors[worker_id].process(
                    index, param.grad.detach()
                )
                aggregate[index] += decoded
                if record_communication:
                    ledger.record_uplink(nbytes, param.numel() * FP32_BYTES)

            running_loss += loss.item() * labels.size(0)
            correct += outputs.argmax(1).eq(labels).sum().item()
            total += labels.size(0)

        optimizer.zero_grad(set_to_none=True)
        for param, buffer in zip(params, aggregate):
            param.grad = buffer.div(num_workers)
        optimizer.step()

        if record_communication:
            ledger.record_downlink(model_bytes * num_workers)

    return running_loss / total, 100.0 * correct / total


def train(
    model: nn.Module,
    worker_loaders: List[DataLoader],
    test_loader: DataLoader,
    compressor: Compressor,
    device: torch.device,
    epochs: int = 10,
    learning_rate: float = 1e-3,
    error_feedback: bool = True,
    name: str = "run",
    label: Optional[str] = None,
    log_every: int = 1,
    verbose: bool = True,
) -> TrainingResult:
    params = [p for p in model.parameters() if p.requires_grad]
    model_bytes = sum(p.numel() for p in params) * FP32_BYTES
    num_workers = len(worker_loaders)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(params, lr=learning_rate)
    worker_compressors = [
        WorkerCompressor(deepcopy(compressor), error_feedback=error_feedback)
        for _ in range(num_workers)
    ]

    result = TrainingResult(
        name=name,
        label=label or compressor.label,
        config={
            "compressor": compressor.name,
            "compressor_label": compressor.label,
            "error_feedback": error_feedback,
            "num_workers": num_workers,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "per_worker_batch_size": worker_loaders[0].batch_size,
            "steps_per_epoch": min(len(loader) for loader in worker_loaders),
            "model_bytes": model_bytes,
        },
    )

    started = time.perf_counter()
    for epoch in range(epochs):
        epoch_started = time.perf_counter()
        train_loss, train_acc = _run_epoch(
            model,
            params,
            worker_loaders,
            worker_compressors,
            criterion,
            optimizer,
            device,
            result.ledger,
            model_bytes,
            num_workers > 1,
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        epoch_seconds = time.perf_counter() - epoch_started

        result.history["train_loss"].append(train_loss)
        result.history["train_accuracy"].append(train_acc)
        result.history["test_loss"].append(test_loss)
        result.history["test_accuracy"].append(test_acc)
        result.history["epoch_seconds"].append(epoch_seconds)
        result.history["cumulative_uplink_mb"].append(result.ledger.uplink_mb)

        if verbose and (epoch + 1) % log_every == 0:
            print(
                f"  epoch {epoch + 1:>2}/{epochs}"
                f" | train {train_loss:.4f}/{train_acc:5.2f}%"
                f" | test {test_loss:.4f}/{test_acc:5.2f}%"
                f" | uplink {result.ledger.uplink_mb:8.1f} MB"
                f" | {epoch_seconds:5.1f}s"
            )

    result.compute_seconds = time.perf_counter() - started
    result.final_test_accuracy = result.history["test_accuracy"][-1]
    result.best_test_accuracy = max(result.history["test_accuracy"])
    return result
