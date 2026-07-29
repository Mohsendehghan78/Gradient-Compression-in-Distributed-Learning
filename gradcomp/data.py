from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR10_CLASSES = (
    "plane",
    "car",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def build_transforms(augment: bool):
    import torchvision.transforms as transforms

    normalize = transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    eval_tf = transforms.Compose([transforms.ToTensor(), normalize])
    if not augment:
        return eval_tf, eval_tf
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_tf, eval_tf


def load_cifar10(
    root: str = "./data", augment: bool = False, download: bool = True
) -> Tuple[Dataset, Dataset]:
    import torchvision

    train_tf, eval_tf = build_transforms(augment)
    trainset = torchvision.datasets.CIFAR10(
        root=root, train=True, download=download, transform=train_tf
    )
    testset = torchvision.datasets.CIFAR10(
        root=root, train=False, download=download, transform=eval_tf
    )
    return trainset, testset


def partition_iid(
    num_samples: int, num_workers: int, seed: int
) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_samples)
    shard = num_samples // num_workers
    return [perm[i * shard : (i + 1) * shard] for i in range(num_workers)]


def partition_dirichlet(
    labels: Sequence[int], num_workers: int, alpha: float, seed: int
) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    num_classes = int(labels.max()) + 1
    buckets: List[List[np.ndarray]] = [[] for _ in range(num_workers)]

    for cls in range(num_classes):
        cls_idx = np.where(labels == cls)[0]
        rng.shuffle(cls_idx)
        proportions = rng.dirichlet(np.repeat(alpha, num_workers))
        cuts = (np.cumsum(proportions) * len(cls_idx)).astype(int)[:-1]
        for worker, chunk in enumerate(np.split(cls_idx, cuts)):
            buckets[worker].append(chunk)

    shards = [np.concatenate(b) if b else np.array([], dtype=int) for b in buckets]
    smallest = min(len(s) for s in shards)
    balanced = []
    for shard in shards:
        rng.shuffle(shard)
        balanced.append(shard[:smallest])
    return balanced


def build_worker_loaders(
    trainset: Dataset,
    num_workers: int,
    per_worker_batch_size: int,
    seed: int,
    partition: str = "iid",
    dirichlet_alpha: float = 0.5,
    dataloader_workers: int = 0,
) -> List[DataLoader]:
    if partition == "iid":
        shards = partition_iid(len(trainset), num_workers, seed)
    elif partition == "dirichlet":
        targets = getattr(trainset, "targets", None)
        if targets is None:
            raise ValueError("dataset has no targets attribute for label partitioning")
        shards = partition_dirichlet(targets, num_workers, dirichlet_alpha, seed)
    else:
        raise ValueError(f"unknown partition scheme: {partition!r}")

    generator = torch.Generator().manual_seed(seed)
    return [
        DataLoader(
            Subset(trainset, shard.tolist()),
            batch_size=per_worker_batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=dataloader_workers,
            generator=generator,
        )
        for shard in shards
    ]


def build_test_loader(
    testset: Dataset, batch_size: int = 512, dataloader_workers: int = 0
) -> DataLoader:
    return DataLoader(
        testset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=dataloader_workers,
    )
