"""Generate publication-quality training and benchmark plots for README.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot_training_curves(history_path: Path, out_path: Path) -> None:
    history = json.loads(history_path.read_text(encoding="utf-8"))
    train_pts = [h for h in history if "train_per_move_loss" in h]
    val_pts = [h for h in history if "val_per_move_loss" in h]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
    if train_pts:
        ax.plot(
            [p["step"] for p in train_pts],
            [p["train_per_move_loss"] for p in train_pts],
            label="Train Loss (per move)",
            linewidth=2.0,
            color="#2563eb",
            alpha=0.85,
        )
    if val_pts:
        ax.plot(
            [p["step"] for p in val_pts],
            [p["val_per_move_loss"] for p in val_pts],
            label="Validation Loss (per move)",
            linewidth=2.4,
            marker="o",
            markersize=4,
            color="#dc2626",
        )

    # Reference lines from prior PyTorch ablations
    ax.axhline(2.3237, linestyle="--", color="#64748b", linewidth=1.2, label="Baseline GPT-2 (2.32)")
    ax.axhline(2.0680, linestyle=":", color="#059669", linewidth=1.4, label="Prior 4-Token Split (2.07)")

    ax.set_title("Per-Move Cross-Entropy Loss (Sub-1M JAX Chess Transformer)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Nats per Move (2 × per-token CE)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_benchmarks(benchmarks_path: Path, out_path: Path) -> None:
    data = json.loads(benchmarks_path.read_text(encoding="utf-8"))
    legal = data.get("legal_eval", {})
    sf = data.get("stockfish_eval", {})

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), dpi=160)

    # Panel 1: Legal move rates
    ax0 = axes[0]
    labels = ["1st Try Legal", "Legal (<=3 Retries)"]
    vals = [
        100.0 * legal.get("legal_rate_first_try", 0.0),
        100.0 * legal.get("legal_rate_with_retry", 0.0),
    ]
    bars = ax0.bar(labels, vals, color=["#2563eb", "#0ea5e9"], width=0.5)
    ax0.set_ylim(0, 105)
    ax0.set_ylabel("Accuracy (%)")
    ax0.set_title("Pure Neural Legal Move Rate", fontweight="bold")
    ax0.grid(axis="y", linestyle="--", alpha=0.3)
    for b, v in zip(bars, vals):
        ax0.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold")

    # Panel 2: Game outcomes vs Stockfish
    ax1 = axes[1]
    outcomes = ["Wins", "Draws", "Losses"]
    counts = [sf.get("wins", 0), sf.get("draws", 0), sf.get("losses", 0)]
    colors = ["#16a34a", "#f59e0b", "#ef4444"]
    bars2 = ax1.bar(outcomes, counts, color=colors, width=0.5)
    ax1.set_ylabel("Games")
    opp = sf.get("opponent", "Stockfish")
    elo = sf.get("estimated_elo", "N/A")
    ax1.set_title(f"vs. {opp} (Est. Elo: {elo})", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    for b, c in zip(bars2, counts):
        ax1.text(b.get_x() + b.get_width() / 2, c + 0.4, str(c), ha="center", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate portfolio charts from training/eval logs")
    parser.add_argument("--history", type=str, default=None)
    parser.add_argument("--benchmarks", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="./assets")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.history and Path(args.history).exists():
        plot_training_curves(Path(args.history), out_dir / "training_curves.png")
    if args.benchmarks and Path(args.benchmarks).exists():
        plot_benchmarks(Path(args.benchmarks), out_dir / "benchmark_summary.png")


if __name__ == "__main__":
    main()
