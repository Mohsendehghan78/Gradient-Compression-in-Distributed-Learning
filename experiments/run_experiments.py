from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gradcomp.data import build_test_loader, load_cifar10
from gradcomp.experiment import (
    PRESETS,
    RunSettings,
    collect_runs,
    run_config,
    save_run,
    write_bundle,
)
from gradcomp.utils import enable_deterministic, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gradient compression in distributed learning: experiment driver"
    )
    parser.add_argument("--preset", choices=sorted(PRESETS), default="core")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--global-batch", type=int, default=384)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--partition", choices=["iid", "dirichlet"], default="iid")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.5)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--dataloader-workers", type=int, default=0)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--only", nargs="*", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    enable_deterministic()

    configs = PRESETS[args.preset]
    if args.only:
        wanted = set(args.only)
        configs = [c for c in configs if c.name in wanted]
        if not configs:
            raise SystemExit(f"no experiment matched --only {args.only}")

    output_dir = Path(args.output_dir)
    raw_dir = output_dir / "raw"

    print(f"device        : {device}")
    print(f"preset        : {args.preset} ({len(configs)} experiments)")
    print(f"seeds         : {args.seeds}")
    print(f"epochs        : {args.epochs}")
    print(f"global batch  : {args.global_batch}")
    print(f"partition     : {args.partition}")

    trainset, testset = load_cifar10(root=args.data_root, augment=args.augment)
    test_loader = build_test_loader(
        testset, dataloader_workers=args.dataloader_workers
    )
    print(f"train samples : {len(trainset)}")
    print(f"test samples  : {len(testset)}")

    settings = RunSettings(
        epochs=args.epochs,
        global_batch=args.global_batch,
        learning_rate=args.learning_rate,
        partition=args.partition,
        dirichlet_alpha=args.dirichlet_alpha,
        augment=args.augment,
        dataloader_workers=args.dataloader_workers,
    )

    for config in configs:
        for seed in args.seeds:
            print(f"\n=== {config.label} | seed {seed} ===")
            payload = run_config(
                config, settings, trainset, test_loader, device, seed
            )
            save_run(payload, raw_dir)
            print(
                f"  -> final {payload['final_test_accuracy']:.2f}%"
                f" | best {payload['best_test_accuracy']:.2f}%"
                f" | uplink {payload['uplink_mb']:.1f} MB"
                f" | ratio {payload['compression_ratio']:.2f}x"
            )

    runs: List[dict] = collect_runs(raw_dir)
    bundle_path = write_bundle(
        runs, vars(args), device, output_dir / "results.json"
    )
    print(f"\nsaved {len(runs)} runs to {bundle_path}")
    print("next: python experiments/make_report.py")


if __name__ == "__main__":
    main()
