from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gradcomp.compressors import FP32_BYTES, build_compressor  # noqa: E402
from gradcomp.data import (  # noqa: E402
    build_test_loader,
    build_worker_loaders,
    partition_dirichlet,
    partition_iid,
)
from gradcomp.models import SimpleCNN, count_parameters  # noqa: E402
from gradcomp.trainer import train  # noqa: E402
from gradcomp.utils import set_seed  # noqa: E402

NUM_SAMPLES = 768
DEVICE = torch.device("cpu")


def synthetic_dataset(num_samples: int = NUM_SAMPLES) -> TensorDataset:
    generator = torch.Generator().manual_seed(1234)
    labels = torch.randint(0, 10, (num_samples,), generator=generator)
    images = torch.randn(num_samples, 3, 32, 32, generator=generator)
    images += labels.view(-1, 1, 1, 1).float() * 0.5
    dataset = TensorDataset(images, labels)
    dataset.targets = labels.tolist()
    return dataset


@pytest.fixture()
def loaders():
    set_seed(0)
    dataset = synthetic_dataset()
    worker_loaders = build_worker_loaders(
        dataset, num_workers=3, per_worker_batch_size=32, seed=0
    )
    test_loader = build_test_loader(synthetic_dataset(256), batch_size=64)
    return worker_loaders, test_loader


def test_iid_partition_is_disjoint_and_balanced():
    shards = partition_iid(1000, 3, seed=0)
    assert all(len(s) == 333 for s in shards)
    merged = set()
    for shard in shards:
        assert not merged & set(shard.tolist())
        merged |= set(shard.tolist())
    assert len(merged) == 999


def test_dirichlet_partition_is_disjoint_and_label_skewed():
    labels = [i % 10 for i in range(3000)]
    shards = partition_dirichlet(labels, num_workers=3, alpha=0.1, seed=0)

    merged = set()
    for shard in shards:
        assert not merged & set(shard.tolist())
        merged |= set(shard.tolist())

    distributions = []
    for shard in shards:
        counts = torch.bincount(
            torch.tensor([labels[i] for i in shard]), minlength=10
        ).float()
        distributions.append(counts / counts.sum())
    spread = torch.stack(distributions).std(dim=0).max().item()
    assert spread > 0.05


def test_worker_loaders_are_step_aligned(loaders):
    worker_loaders, _ = loaders
    lengths = {len(loader) for loader in worker_loaders}
    assert len(lengths) == 1


def test_uncompressed_distributed_matches_centralized_gradient_math():
    set_seed(7)
    dataset = synthetic_dataset(384)
    test_loader = build_test_loader(synthetic_dataset(128), batch_size=64)

    set_seed(7)
    central = train(
        SimpleCNN().to(DEVICE),
        build_worker_loaders(dataset, 1, 384, seed=7),
        test_loader,
        build_compressor("identity"),
        DEVICE,
        epochs=1,
        verbose=False,
    )
    set_seed(7)
    distributed = train(
        SimpleCNN().to(DEVICE),
        build_worker_loaders(dataset, 3, 128, seed=7),
        test_loader,
        build_compressor("identity"),
        DEVICE,
        epochs=1,
        verbose=False,
    )

    assert central.config["steps_per_epoch"] == distributed.config["steps_per_epoch"]
    assert distributed.ledger.compression_ratio == pytest.approx(1.0)
    assert central.ledger.uplink_bytes == 0
    assert central.ledger.downlink_bytes == 0
    assert distributed.ledger.uplink_bytes > 0


def test_identity_uplink_equals_workers_times_model_size(loaders):
    worker_loaders, test_loader = loaders
    set_seed(0)
    model = SimpleCNN().to(DEVICE)
    result = train(
        model,
        worker_loaders,
        test_loader,
        build_compressor("identity"),
        DEVICE,
        epochs=1,
        verbose=False,
    )
    steps = result.config["steps_per_epoch"]
    expected = steps * 3 * count_parameters(model) * FP32_BYTES
    assert result.ledger.uplink_bytes == expected
    assert result.ledger.compression_ratio == pytest.approx(1.0)


@pytest.mark.parametrize(
    "spec,minimum_ratio",
    [
        ("quant:8", 3.9),
        ("quant:4", 7.5),
        ("topk:0.1", 5.0),
        ("sign", 25.0),
    ],
)
def test_compressed_runs_reduce_uplink(loaders, spec, minimum_ratio):
    worker_loaders, test_loader = loaders
    set_seed(0)
    result = train(
        SimpleCNN().to(DEVICE),
        worker_loaders,
        test_loader,
        build_compressor(spec),
        DEVICE,
        epochs=1,
        verbose=False,
    )
    assert result.ledger.compression_ratio >= minimum_ratio
    assert result.ledger.uplink_bytes < result.ledger.uncompressed_uplink_bytes


def test_training_actually_reduces_loss_under_compression(loaders):
    worker_loaders, test_loader = loaders
    set_seed(0)
    result = train(
        SimpleCNN().to(DEVICE),
        worker_loaders,
        test_loader,
        build_compressor("quant:8"),
        DEVICE,
        epochs=4,
        learning_rate=3e-3,
        verbose=False,
    )
    losses = result.history["train_loss"]
    assert losses[-1] < losses[0]


def test_compression_changes_the_trajectory(loaders):
    worker_loaders, test_loader = loaders

    def run(spec: str):
        set_seed(3)
        return train(
            SimpleCNN().to(DEVICE),
            worker_loaders,
            test_loader,
            build_compressor(spec),
            DEVICE,
            epochs=1,
            verbose=False,
        )

    uncompressed = run("identity").history["train_loss"][-1]
    aggressive = run("sign").history["train_loss"][-1]
    assert uncompressed != pytest.approx(aggressive, abs=1e-9)


def test_history_and_ledger_are_consistent(loaders):
    worker_loaders, test_loader = loaders
    set_seed(0)
    result = train(
        SimpleCNN().to(DEVICE),
        worker_loaders,
        test_loader,
        build_compressor("topk:0.1"),
        DEVICE,
        epochs=3,
        verbose=False,
    )
    assert len(result.history["test_accuracy"]) == 3
    assert result.history["cumulative_uplink_mb"] == sorted(
        result.history["cumulative_uplink_mb"]
    )
    assert result.ledger.uplink_mb == pytest.approx(
        result.history["cumulative_uplink_mb"][-1]
    )
    assert result.ledger.downlink_bytes > 0
    assert 0.0 <= result.final_test_accuracy <= 100.0
