from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gradcomp.comm import BYTES_PER_MB, projected_wall_clock

PALETTE = [
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52",
    "#8172B3",
    "#937860",
    "#DA8BC3",
    "#8C8C8C",
    "#CCB974",
    "#64B5CD",
]

BANDWIDTHS_MBPS = [10, 50, 100, 500, 1000]
REFERENCE_BANDWIDTH_MBPS = 100


def load_runs(results_path: Path) -> Tuple[pd.DataFrame, Dict]:
    with results_path.open(encoding="utf-8") as handle:
        bundle = json.load(handle)

    rows = []
    for run in bundle["runs"]:
        rows.append(
            {
                "name": run["name"],
                "label": run["label"],
                "seed": run["seed"],
                "final_accuracy": run["final_test_accuracy"],
                "best_accuracy": run["best_test_accuracy"],
                "uplink_mb": run["uplink_mb"],
                "downlink_mb": run["downlink_mb"],
                "uncompressed_uplink_mb": run["uncompressed_uplink_mb"],
                "compression_ratio": run["compression_ratio"],
                "compute_seconds": run["compute_seconds"],
                "workers": run["config"]["num_workers"],
                "error_feedback": run["config"]["error_feedback"],
                "test_accuracy_curve": run["history"]["test_accuracy"],
            }
        )
    return pd.DataFrame(rows), bundle


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["name", "label"], sort=False)
        .agg(
            seeds=("seed", "count"),
            accuracy_mean=("final_accuracy", "mean"),
            accuracy_std=("final_accuracy", "std"),
            best_accuracy_mean=("best_accuracy", "mean"),
            uplink_mb=("uplink_mb", "mean"),
            downlink_mb=("downlink_mb", "mean"),
            uncompressed_uplink_mb=("uncompressed_uplink_mb", "mean"),
            compression_ratio=("compression_ratio", "mean"),
            compute_seconds=("compute_seconds", "mean"),
            workers=("workers", "first"),
        )
        .reset_index()
    )
    grouped["accuracy_std"] = grouped["accuracy_std"].fillna(0.0)

    reference = grouped[grouped["name"] == "distributed_fp32"]
    if reference.empty:
        reference = grouped.iloc[[0]]
    reference_accuracy = float(reference["accuracy_mean"].iloc[0])
    reference_uplink = float(reference["uplink_mb"].iloc[0])

    grouped["accuracy_delta"] = grouped["accuracy_mean"] - reference_accuracy
    grouped["uplink_reduction_pct"] = np.where(
        grouped["uplink_mb"] > 0,
        (reference_uplink - grouped["uplink_mb"]) / reference_uplink * 100.0,
        np.nan,
    )
    grouped["projected_seconds"] = grouped.apply(
        lambda row: projected_wall_clock(
            row["compute_seconds"],
            row["uplink_mb"] * BYTES_PER_MB,
            row["downlink_mb"] * BYTES_PER_MB,
            REFERENCE_BANDWIDTH_MBPS,
        ),
        axis=1,
    )
    return grouped


def pareto_mask(uplink: np.ndarray, accuracy: np.ndarray) -> np.ndarray:
    mask = np.ones(len(uplink), dtype=bool)
    for i in range(len(uplink)):
        dominated = (
            (uplink <= uplink[i]) & (accuracy >= accuracy[i])
        ) & ((uplink < uplink[i]) | (accuracy > accuracy[i]))
        mask[i] = not dominated.any()
    return mask


def plot_learning_curves(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    shortest = min(len(c) for c in df["test_accuracy_curve"])
    for index, (name, group) in enumerate(df.groupby("name", sort=False)):
        curves = np.array(
            [c[:shortest] for c in group["test_accuracy_curve"]], dtype=float
        )
        epochs = np.arange(1, curves.shape[1] + 1)
        mean = curves.mean(axis=0)
        color = PALETTE[index % len(PALETTE)]
        ax.plot(epochs, mean, marker="o", markersize=4, color=color,
                label=group["label"].iloc[0])
        if curves.shape[0] > 1:
            std = curves.std(axis=0)
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.15)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Convergence under gradient compression")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_pareto(summary: pd.DataFrame, out: Path) -> None:
    data = summary[summary["uplink_mb"] > 0].reset_index(drop=True)
    uplink = data["uplink_mb"].to_numpy()
    accuracy = data["accuracy_mean"].to_numpy()
    on_front = pareto_mask(uplink, accuracy)

    fig, ax = plt.subplots(figsize=(12, 6.5))
    front = data[on_front].sort_values("uplink_mb")
    ax.plot(front["uplink_mb"], front["accuracy_mean"], color="#444444",
            linestyle="--", linewidth=1.2, zorder=1, label="Pareto front")

    ordered = list(data.sort_values(["uplink_mb", "accuracy_mean"]).index)
    for rank, index in enumerate(ordered, start=1):
        row = data.loc[index]
        marker = "*" if on_front[index] else "o"
        ax.errorbar(
            row["uplink_mb"],
            row["accuracy_mean"],
            yerr=row["accuracy_std"],
            fmt=marker,
            markersize=20 if marker == "*" else 12,
            color=PALETTE[rank % len(PALETTE)],
            ecolor=PALETTE[rank % len(PALETTE)],
            capsize=4,
            markeredgecolor="black",
            markeredgewidth=0.8,
            zorder=3,
            label=f"{rank}. {row['label']}"
            + ("  (Pareto-optimal)" if on_front[index] else ""),
        )
        ax.annotate(
            str(rank),
            (row["uplink_mb"], row["accuracy_mean"]),
            xytext=(0, -16),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            zorder=6,
        )

    ax.set_xscale("log")
    left_limit, right_limit = ax.get_xlim()
    ax.set_xlim(left_limit * 0.6, right_limit * 1.6)
    ax.margins(y=0.16)
    ax.set_xlabel("Total uplink volume (MB, log scale) — lower is better")
    ax.set_ylabel("Final test accuracy (%) — higher is better")
    ax.set_title("Accuracy vs communication cost (upper-left dominates)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(
        fontsize=8.5,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=True,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_compression_summary(summary: pd.DataFrame, out: Path) -> None:
    data = summary[summary["uplink_mb"] > 0].reset_index(drop=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.5))
    positions = np.arange(len(data))
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(data))]

    left.barh(positions, data["uplink_mb"], color=colors, edgecolor="black")
    left.set_yticks(positions)
    left.set_yticklabels(data["label"], fontsize=8)
    left.invert_yaxis()
    left.set_xlabel("Total uplink volume (MB)")
    left.set_title("Communication cost")
    left.grid(alpha=0.3, axis="x")
    for pos, value in zip(positions, data["uplink_mb"]):
        left.text(value, pos, f" {value:.1f}", va="center", fontsize=8)

    right.barh(positions, data["compression_ratio"], color=colors, edgecolor="black")
    right.set_yticks(positions)
    right.set_yticklabels([])
    right.invert_yaxis()
    right.set_xlabel("Measured uplink compression ratio")
    right.set_title("Compression ratio")
    right.grid(alpha=0.3, axis="x")
    for pos, value in zip(positions, data["compression_ratio"]):
        right.text(value, pos, f" {value:.2f}x", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_bandwidth_projection(summary: pd.DataFrame, out: Path) -> None:
    data = summary[summary["uplink_mb"] > 0].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for index, row in data.iterrows():
        seconds = [
            projected_wall_clock(
                row["compute_seconds"],
                row["uplink_mb"] * BYTES_PER_MB,
                row["downlink_mb"] * BYTES_PER_MB,
                bandwidth,
            )
            for bandwidth in BANDWIDTHS_MBPS
        ]
        ax.plot(
            BANDWIDTHS_MBPS,
            seconds,
            marker="o",
            markersize=5,
            color=PALETTE[index % len(PALETTE)],
            label=row["label"],
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Link bandwidth (Mbps, log scale)")
    ax.set_ylabel("Projected training wall-clock (s, log scale)")
    ax.set_title("Projected training time under a bandwidth model")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    def render(value: object) -> str:
        if isinstance(value, float):
            return "—" if np.isnan(value) else f"{value:.2f}"
        return str(value)

    header = "| " + " | ".join(frame.columns) + " |"
    divider = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = [
        "| " + " | ".join(render(v) for v in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *rows])


def write_markdown(summary: pd.DataFrame, bundle: Dict, out: Path) -> None:
    env = bundle["environment"]
    args = bundle["arguments"]

    table = summary[
        [
            "label",
            "seeds",
            "accuracy_mean",
            "accuracy_std",
            "accuracy_delta",
            "uplink_mb",
            "uplink_reduction_pct",
            "compression_ratio",
        ]
    ].copy()
    table.columns = [
        "Method",
        "Seeds",
        "Accuracy (%)",
        "Std",
        "Δ vs FP32",
        "Uplink (MB)",
        "Uplink saved (%)",
        "Ratio",
    ]

    lines: List[str] = []
    lines.append("# Experimental Report\n")
    lines.append(
        "Auto-generated by `experiments/make_report.py`. "
        "All numbers are averages over the listed seeds.\n"
    )
    workers = int(summary["workers"].max())
    runs_per_config = int(summary["seeds"].max())
    seed_ids = args.get("seeds")

    lines.append("## Configuration\n")
    lines.append(f"- Epochs: {args.get('epochs', 'n/a')}")
    lines.append(f"- Global batch size: {args.get('global_batch', 'n/a')}")
    lines.append(f"- Workers: {workers}")
    lines.append(f"- Partition: {args.get('partition', 'n/a')}")
    if seed_ids:
        lines.append(f"- Seeds: {seed_ids} ({runs_per_config} runs per configuration)")
    else:
        lines.append(f"- Runs per configuration: {runs_per_config}")
    lines.append(f"- Device: {env.get('device')} ({env.get('gpu')})")
    lines.append(f"- PyTorch: {env.get('torch')} | Python: {env.get('python')}")
    lines.append(f"- Git revision: {env.get('git_revision')}\n")

    lines.append("## Results\n")
    lines.append(dataframe_to_markdown(table))
    lines.append("")

    reference = summary[summary["name"] == "distributed_fp32"]
    if not reference.empty:
        lines.append(
            f"\nReference for Δ and savings: **{reference['label'].iloc[0]}** "
            f"({reference['accuracy_mean'].iloc[0]:.2f}% accuracy, "
            f"{reference['uplink_mb'].iloc[0]:.1f} MB uplink).\n"
        )

    compressed = summary[summary["uplink_mb"] > 0].reset_index(drop=True)
    on_front = pareto_mask(
        compressed["uplink_mb"].to_numpy(), compressed["accuracy_mean"].to_numpy()
    )
    lines.append("## Pareto-optimal methods\n")
    for _, row in compressed[on_front].sort_values("uplink_mb").iterrows():
        lines.append(
            f"- **{row['label']}** — {row['accuracy_mean']:.2f}% accuracy, "
            f"{row['uplink_mb']:.1f} MB uplink, {row['compression_ratio']:.2f}x compression"
        )
    lines.append("")

    lines.append("## Figures\n")
    for figure in (
        "learning_curves.png",
        "accuracy_vs_communication.png",
        "compression_summary.png",
        "bandwidth_projection.png",
    ):
        lines.append(f"![{figure}](figures/{figure})")
    lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build figures and report tables")
    parser.add_argument("--results", default="results/results.json")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        raise SystemExit(
            f"{results_path} not found — run experiments/run_experiments.py first"
        )

    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    df, bundle = load_runs(results_path)
    summary = aggregate(df)

    summary.to_csv(output_dir / "summary.csv", index=False)

    plot_learning_curves(df, figures_dir / "learning_curves.png")
    plot_pareto(summary, figures_dir / "accuracy_vs_communication.png")
    plot_compression_summary(summary, figures_dir / "compression_summary.png")
    plot_bandwidth_projection(summary, figures_dir / "bandwidth_projection.png")
    write_markdown(summary, bundle, output_dir / "REPORT.md")

    print(summary.to_string(index=False))
    print(f"\nwrote {output_dir / 'REPORT.md'}")
    print(f"wrote {output_dir / 'summary.csv'}")
    print(f"wrote 4 figures to {figures_dir}")


if __name__ == "__main__":
    main()
