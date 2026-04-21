"""
Evaluation for BC Gaze Models.

Metrics (matching mini sprint spec):
1. Task Performance:
   - Success rate
   - Time to correct fixation (avg steps)

2. Gaze Behavior:
   - Gaze switch count per episode
   - Average fixation duration
   - % alignment with human gaze

3. Robustness:
   - Performance under different gaze noise levels (99%, 95%, 90%, 80%, 60%, 40%)
"""

import numpy as np
import torch
from typing import Optional
from dataclasses import dataclass, field

from env import (
    GazeEnv, EnvConfig, NUM_ACTIONS,
    ACTION_LOOK_HUMAN, ACTION_MAINTAIN, ACTION_NAMES,
)
from models import GazeMLP, GazeLSTM


@dataclass
class EvalMetrics:
    """Aggregated evaluation metrics."""
    # Task performance
    success_rate: float = 0.0
    avg_steps_to_success: float = 0.0
    avg_episode_length: float = 0.0

    # Gaze behavior
    avg_gaze_switches: float = 0.0
    avg_fixation_duration: float = 0.0
    human_gaze_alignment: float = 0.0

    # Per-action distribution
    action_distribution: np.ndarray = field(default_factory=lambda: np.zeros(NUM_ACTIONS))

    def __str__(self):
        lines = [
            f"  Success Rate:         {self.success_rate:.2%}",
            f"  Avg Steps (success):  {self.avg_steps_to_success:.1f}",
            f"  Avg Episode Length:   {self.avg_episode_length:.1f}",
            f"  Avg Gaze Switches:    {self.avg_gaze_switches:.1f}",
            f"  Avg Fixation Duration:{self.avg_fixation_duration:.1f} steps",
            f"  Human Gaze Alignment: {self.human_gaze_alignment:.2%}",
            f"  Action Distribution:  {dict(zip(ACTION_NAMES, self.action_distribution.round(3)))}",
        ]
        return "\n".join(lines)


def rollout_mlp(
    model: GazeMLP,
    env: GazeEnv,
    num_episodes: int = 500,
    deterministic: bool = True,
    device: str = "cpu",
) -> EvalMetrics:
    """Evaluate MLP policy via rollout."""
    model.eval()
    return _rollout(model, env, num_episodes, deterministic, device, is_lstm=False)


def rollout_lstm(
    model: GazeLSTM,
    env: GazeEnv,
    num_episodes: int = 500,
    deterministic: bool = True,
    device: str = "cpu",
) -> EvalMetrics:
    """Evaluate LSTM policy via rollout."""
    model.eval()
    return _rollout(model, env, num_episodes, deterministic, device, is_lstm=True)


def _rollout(
    model,
    env: GazeEnv,
    num_episodes: int,
    deterministic: bool,
    device: str,
    is_lstm: bool,
) -> EvalMetrics:
    """Core rollout logic for both model types."""

    successes = 0
    steps_to_success = []
    episode_lengths = []
    all_gaze_switches = []
    all_fixation_durations = []
    all_alignment_rates = []
    all_actions = []

    for ep in range(num_episodes):
        obs = env.reset()

        if is_lstm:
            model.reset_hidden(batch_size=1, device=device)

        done = False
        ep_actions = []
        prev_fixation = None
        fixation_runs = []
        current_run = 0
        switches = 0
        aligned_steps = 0
        total_steps = 0

        while not done:
            obs_tensor = torch.tensor(obs["flat"], dtype=torch.float32, device=device)
            action = model.get_action(obs_tensor, deterministic=deterministic)
            ep_actions.append(action)

            # Track gaze switches
            current_fix = np.argmax(obs["current_fixation"])
            if prev_fixation is not None and current_fix != prev_fixation:
                switches += 1
                if current_run > 0:
                    fixation_runs.append(current_run)
                current_run = 0
            current_run += 1
            prev_fixation = current_fix

            # Track alignment with human gaze
            human_target = np.argmax(obs["human_gaze"][:3])  # which object
            robot_looking_at_obj = current_fix - 1 if current_fix >= 1 else -1
            if robot_looking_at_obj == human_target:
                aligned_steps += 1
            total_steps += 1

            obs, reward, done, info = env.step(action)

        # Finalize fixation run
        if current_run > 0:
            fixation_runs.append(current_run)

        # Record episode stats
        episode_lengths.append(info["steps"])
        if info["success"]:
            successes += 1
            steps_to_success.append(info["steps"])

        all_gaze_switches.append(switches)
        if fixation_runs:
            all_fixation_durations.append(np.mean(fixation_runs))
        all_alignment_rates.append(aligned_steps / max(total_steps, 1))
        all_actions.extend(ep_actions)

    # Aggregate
    metrics = EvalMetrics(
        success_rate=successes / num_episodes,
        avg_steps_to_success=np.mean(steps_to_success) if steps_to_success else float("inf"),
        avg_episode_length=np.mean(episode_lengths),
        avg_gaze_switches=np.mean(all_gaze_switches),
        avg_fixation_duration=np.mean(all_fixation_durations) if all_fixation_durations else 0,
        human_gaze_alignment=np.mean(all_alignment_rates),
        action_distribution=np.bincount(all_actions, minlength=NUM_ACTIONS).astype(float)
            / max(len(all_actions), 1),
    )

    return metrics


def robustness_sweep(
    model,
    noise_levels: list = [0.99, 0.95, 0.90, 0.80, 0.60, 0.40],
    num_episodes: int = 500,
    deterministic: bool = True,
    device: str = "cpu",
    is_lstm: bool = False,
) -> dict:
    """
    Evaluate model under different human gaze noise levels.
    Matches the mini sprint evaluation spec.
    """
    results = {}

    for noise in noise_levels:
        config = EnvConfig(human_gaze_accuracy=noise)
        env = GazeEnv(config)
        env.seed(42)

        if is_lstm:
            metrics = rollout_lstm(model, env, num_episodes, deterministic, device)
        else:
            metrics = rollout_mlp(model, env, num_episodes, deterministic, device)

        results[noise] = metrics
        print(f"  Noise={noise:.0%}: success={metrics.success_rate:.2%}, "
              f"steps={metrics.avg_steps_to_success:.1f}, "
              f"switches={metrics.avg_gaze_switches:.1f}")

    return results


def offline_accuracy(model, dataset: dict, device: str = "cpu") -> dict:
    """Compute per-class accuracy on the flat dataset."""
    model.eval()
    obs = torch.tensor(dataset["observations"], dtype=torch.float32, device=device)
    actions = torch.tensor(dataset["actions"], dtype=torch.long, device=device)

    with torch.no_grad():
        if isinstance(model, GazeMLP):
            logits = model(obs)
        else:
            # For LSTM, just run as single-step (no temporal context)
            logits = model(obs.unsqueeze(1))[0].squeeze(1)

        preds = logits.argmax(dim=-1)

    correct = (preds == actions).cpu().numpy()
    overall_acc = correct.mean()

    # Per-class
    per_class = {}
    actions_np = actions.cpu().numpy()
    for c in range(NUM_ACTIONS):
        mask = actions_np == c
        if mask.sum() > 0:
            per_class[ACTION_NAMES[c]] = correct[mask].mean()
        else:
            per_class[ACTION_NAMES[c]] = float("nan")

    # Confusion matrix
    from collections import Counter
    confusion = np.zeros((NUM_ACTIONS, NUM_ACTIONS), dtype=int)
    preds_np = preds.cpu().numpy()
    for true, pred in zip(actions_np, preds_np):
        confusion[true, pred] += 1

    return {
        "overall_accuracy": overall_acc,
        "per_class_accuracy": per_class,
        "confusion_matrix": confusion,
    }