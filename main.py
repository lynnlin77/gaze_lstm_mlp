"""
Main runner for Project 2: BC Baseline for Gaze Control.

Usage:
    python main.py                    # Run full pipeline
    python main.py --model mlp        # MLP only
    python main.py --model lstm       # LSTM only
    python main.py --episodes 10000   # More training data
    python main.py --skip-train       # Evaluate existing checkpoints
"""

import argparse
import json
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env import GazeEnv, EnvConfig, ACTION_NAMES, NUM_ACTIONS
from teacher import collect_episodes
from train import train_mlp, train_lstm
from evaluate import (
    rollout_mlp, rollout_lstm,
    robustness_sweep, offline_accuracy,
)
from models import GazeMLP, GazeLSTM


def parse_args():
    parser = argparse.ArgumentParser(description="BC Baseline for Gaze Control")
    parser.add_argument("--model", type=str, default="both", choices=["mlp", "lstm", "both"])
    parser.add_argument("--episodes", type=int, default=5000, help="Number of training episodes")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seq-len", type=int, default=20, help="LSTM sequence length")
    parser.add_argument("--noise", type=float, default=0.95, help="Human gaze accuracy for training data")
    parser.add_argument("--eval-episodes", type=int, default=500)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="results")
    return parser.parse_args()


def plot_training_curves(mlp_hist, lstm_hist, save_path):
    """Plot training loss and validation accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    ax = axes[0]
    if mlp_hist:
        ax.plot(mlp_hist["train_loss"], label="MLP Train", color="tab:blue")
        ax.plot(mlp_hist["val_loss"], label="MLP Val", color="tab:blue", linestyle="--")
    if lstm_hist:
        ax.plot(lstm_hist["train_loss"], label="LSTM Train", color="tab:orange")
        ax.plot(lstm_hist["val_loss"], label="LSTM Val", color="tab:orange", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Training & Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Accuracy
    ax = axes[1]
    if mlp_hist:
        ax.plot(mlp_hist["val_acc"], label="MLP", color="tab:blue")
    if lstm_hist:
        ax.plot(lstm_hist["val_acc"], label="LSTM", color="tab:orange")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Validation Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved training curves to {save_path}")


def plot_robustness(mlp_results, lstm_results, save_path):

    noise_levels = sorted(mlp_results.keys() if mlp_results else lstm_results.keys())

    metrics_to_plot = [
        ("Success Rate", lambda m: m.success_rate, "Rate"),
        ("Avg Steps to Success", lambda m: m.avg_steps_to_success, "Steps"),
        ("Gaze Switches / Episode", lambda m: m.avg_gaze_switches, "Switches"),
        ("Avg Fixation Duration", lambda m: m.avg_fixation_duration, "Steps"),
        ("Human Gaze Alignment", lambda m: m.human_gaze_alignment, "Rate"),
    ]

    fig, axes = plt.subplots(len(metrics_to_plot), 1, figsize=(8, 18))
    if len(metrics_to_plot) == 1:
        axes = [axes]

    x_labels = [f"{n:.0%}" for n in noise_levels]

    for ax, (title, metric_fn, ykind) in zip(axes, metrics_to_plot):
        if mlp_results:
            mlp_vals = [metric_fn(mlp_results[n]) for n in noise_levels]
            ax.plot(x_labels, mlp_vals, "o-", label="MLP")
        if lstm_results:
            lstm_vals = [metric_fn(lstm_results[n]) for n in noise_levels]
            ax.plot(x_labels, lstm_vals, "s-", label="LSTM")

        ax.set_title(title)
        ax.set_xlabel("Human Gaze Accuracy")
        ax.set_ylabel(title)

        # nicer formatting for rates
        if ykind == "Rate":
            ax.set_ylim(0, 1.05)

        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved robustness plot to {save_path}")


def plot_confusion_matrix(confusion, model_name, save_path):
    """Plot confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    # Normalize rows
    row_sums = confusion.sum(axis=1, keepdims=True)
    norm_conf = np.where(row_sums > 0, confusion / row_sums, 0)

    im = ax.imshow(norm_conf, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_ACTIONS))
    ax.set_yticks(range(NUM_ACTIONS))
    ax.set_xticklabels(ACTION_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(ACTION_NAMES, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{model_name} Confusion Matrix (normalized)")

    for i in range(NUM_ACTIONS):
        for j in range(NUM_ACTIONS):
            color = "white" if norm_conf[i, j] > 0.5 else "black"
            ax.text(j, i, f"{norm_conf[i, j]:.2f}", ha="center", va="center",
                    color=color, fontsize=9)

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    args = parse_args()

    # Seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ── Step 1: Collect data ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 1: Collecting demonstration data")
    print("=" * 60)

    dataset = collect_episodes(
        num_episodes=args.episodes,
        env_config={"human_gaze_accuracy": args.noise},
        teacher_seed=args.seed,
        env_seed=args.seed + 1,
    )

    # ── Step 2: Train models ─────────────────────────────────────────────
    mlp_result = None
    lstm_result = None

    if not args.skip_train:
        if args.model in ("mlp", "both"):
            print()
            mlp_result = train_mlp(
                dataset,
                lr=args.lr,
                batch_size=args.batch_size,
                num_epochs=args.epochs,
                device=device,
            )

        if args.model in ("lstm", "both"):
            print()
            lstm_result = train_lstm(
                dataset,
                seq_len=args.seq_len,
                lr=args.lr,
                batch_size=min(args.batch_size, 64),
                num_epochs=args.epochs,
                device=device,
            )

        # Plot training curves
        plot_training_curves(
            mlp_result["history"] if mlp_result else None,
            lstm_result["history"] if lstm_result else None,
            os.path.join(args.output_dir, "training_curves.png"),
        )
    else:
        # Load existing checkpoints
        obs_dim = dataset["observations"].shape[1]
        if args.model in ("mlp", "both") and os.path.exists("checkpoints/mlp_best.pt"):
            model = GazeMLP(obs_dim=obs_dim).to(device)
            model.load_state_dict(torch.load("checkpoints/mlp_best.pt", weights_only=True))
            mlp_result = {"model": model}
        if args.model in ("lstm", "both") and os.path.exists("checkpoints/lstm_best.pt"):
            model = GazeLSTM(obs_dim=obs_dim).to(device)
            model.load_state_dict(torch.load("checkpoints/lstm_best.pt", weights_only=True))
            lstm_result = {"model": model}

    # ── Step 3: Offline evaluation ───────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: Offline Evaluation (Action Prediction Accuracy)")
    print("=" * 60)

    if mlp_result:
        print("\nMLP:")
        mlp_offline = offline_accuracy(mlp_result["model"], dataset, device)
        print(f"  Overall accuracy: {mlp_offline['overall_accuracy']:.3%}")
        print(f"  Per-class: {mlp_offline['per_class_accuracy']}")
        plot_confusion_matrix(
            mlp_offline["confusion_matrix"], "MLP",
            os.path.join(args.output_dir, "mlp_confusion.png"),
        )

    if lstm_result:
        print("\nLSTM:")
        lstm_offline = offline_accuracy(lstm_result["model"], dataset, device)
        print(f"  Overall accuracy: {lstm_offline['overall_accuracy']:.3%}")
        print(f"  Per-class: {lstm_offline['per_class_accuracy']}")
        plot_confusion_matrix(
            lstm_offline["confusion_matrix"], "LSTM",
            os.path.join(args.output_dir, "lstm_confusion.png"),
        )

    # ── Step 4: Rollout evaluation ───────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4: Rollout Evaluation (in environment)")
    print("=" * 60)

    eval_env = GazeEnv(EnvConfig(human_gaze_accuracy=args.noise))
    eval_env.seed(args.seed + 100)

    if mlp_result:
        print("\nMLP Rollout:")
        mlp_metrics = rollout_mlp(
            mlp_result["model"], eval_env, args.eval_episodes,
            deterministic=True, device=device,
        )
        print(mlp_metrics)

    if lstm_result:
        print("\nLSTM Rollout:")
        eval_env.seed(args.seed + 100)  # same seed for fair comparison
        lstm_metrics = rollout_lstm(
            lstm_result["model"], eval_env, args.eval_episodes,
            deterministic=True, device=device,
        )
        print(lstm_metrics)

    # ── Step 5: Robustness sweep ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 5: Robustness Sweep (varying gaze noise)")
    print("=" * 60)

    noise_levels = [0.99, 0.95, 0.90, 0.80, 0.60, 0.40]
    mlp_robust = None
    lstm_robust = None

    if mlp_result:
        print("\nMLP Robustness:")
        mlp_robust = robustness_sweep(
            mlp_result["model"], noise_levels, args.eval_episodes,
            device=device, is_lstm=False,
        )

    if lstm_result:
        print("\nLSTM Robustness:")
        lstm_robust = robustness_sweep(
            lstm_result["model"], noise_levels, args.eval_episodes,
            device=device, is_lstm=True,
        )

    plot_robustness(
        mlp_robust, lstm_robust,
        os.path.join(args.output_dir, "robustness_sweep.png"),
    )

    # ── Step 6: Save summary ─────────────────────────────────────────────
    summary = {
        "config": vars(args),
        "dataset": {
            "num_episodes": dataset["num_episodes"],
            "total_steps": dataset["total_steps"],
            "teacher_success_rate": float(dataset["success_rate"]),
        },
    }

    if mlp_result:
        summary["mlp"] = {
            "best_val_acc": float(mlp_result.get("best_val_acc", 0)),
            "rollout_success_rate": float(mlp_metrics.success_rate),
            "rollout_avg_steps": float(mlp_metrics.avg_steps_to_success),
            "robustness": {
                str(k): float(v.success_rate) for k, v in (mlp_robust or {}).items()
            },
        }

    if lstm_result:
        summary["lstm"] = {
            "best_val_acc": float(lstm_result.get("best_val_acc", 0)),
            "rollout_success_rate": float(lstm_metrics.success_rate),
            "rollout_avg_steps": float(lstm_metrics.avg_steps_to_success),
            "robustness": {
                str(k): float(v.success_rate) for k, v in (lstm_robust or {}).items()
            },
        }

    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to {summary_path}")

    print("\n" + "=" * 60)
    print("DONE! Check the results/ directory for plots and metrics.")
    print("=" * 60)


if __name__ == "__main__":
    main()