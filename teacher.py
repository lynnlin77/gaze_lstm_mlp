"""
Synthetic Teacher Policy for generating training data. (can be replaced later by real training data)

The teacher is a heuristic that mimics reasonable human-like gaze behavior.
- Checks human gaze periodically
- Follows human gaze signal to look at suggested object
- Maintains fixation for a few steps (human-like sustained attention)
- Occasionally explores other objects
"""

import numpy as np
from typing import List, Tuple, Optional
from env import (
    GazeEnv, EnvConfig, NUM_ACTIONS, NUM_OBJECTS,
    ACTION_LOOK_HUMAN, ACTION_LOOK_OBJ1, ACTION_MAINTAIN, ACTION_NAMES,
)


class SyntheticTeacher:
    """
    Heuristic teacher policy that generates human-like gaze demonstrations.

    Behavior:
    1. Start by looking at human to get gaze signal
    2. Follow human gaze to target object
    3. Maintain fixation for sustain_duration steps
    4. Periodically re-check human (every check_interval steps)
    5. Small chance of exploring random objects (exploration_prob)
    """

    def __init__(
        self,
        check_human_prob: float = 0.15,
        maintain_prob: float = 0.4,
        explore_prob: float = 0.05,
        seed: int = 42,
    ):
        self.check_human_prob = check_human_prob
        self.maintain_prob = maintain_prob
        self.explore_prob = explore_prob
        self.rng = np.random.default_rng(seed)
        self._last_human_gaze_target = None
        self._steps_since_check = 0

    def reset(self):
        self._last_human_gaze_target = None
        self._steps_since_check = 0

    def act(self, obs: dict) -> int:
        """Select action given observation."""
        human_gaze = obs["human_gaze"]
        current_fix = obs["current_fixation"]
        current_fix_idx = np.argmax(current_fix)

        self._steps_since_check += 1

        # Decode human gaze signal (which object it points to)
        gaze_target_obj = np.argmax(human_gaze[:NUM_OBJECTS])

        # If currently looking at human, follow the gaze signal
        if current_fix_idx == ACTION_LOOK_HUMAN:
            self._last_human_gaze_target = gaze_target_obj
            self._steps_since_check = 0
            # Move to the object human is looking at
            return gaze_target_obj + 1  # ACTION_LOOK_OBJ{i+1}

        # Random exploration
        if self.rng.random() < self.explore_prob:
            other_objs = [i + 1 for i in range(NUM_OBJECTS) if (i + 1) != current_fix_idx]
            return self.rng.choice(other_objs)

        # Periodically check human
        if self.rng.random() < self.check_human_prob or self._steps_since_check > 8:
            return ACTION_LOOK_HUMAN

        # Maintain current fixation (human-like sustained attention)
        if self.rng.random() < self.maintain_prob:
            return ACTION_MAINTAIN

        # Default: follow last known human gaze
        if self._last_human_gaze_target is not None:
            target_action = self._last_human_gaze_target + 1
            if current_fix_idx != target_action:
                return target_action

        return ACTION_MAINTAIN


def collect_episodes(
    num_episodes: int = 5000,
    env_config: Optional[dict] = None,
    teacher_seed: int = 42,
    env_seed: int = 0,
    verbose: bool = True,
) -> dict:
    """
    Collect demonstration episodes from the synthetic teacher.

    Returns dict with:
      - observations: list of (T, obs_dim) arrays
      - actions: list of (T,) arrays
      - episode_infos: list of info dicts
    """
    from env import EnvConfig

    config = EnvConfig(**(env_config or {}))
    env = GazeEnv(config)
    env.seed(env_seed)
    teacher = SyntheticTeacher(seed=teacher_seed)

    all_obs = []
    all_actions = []
    all_infos = []

    successes = 0

    for ep in range(num_episodes):
        obs = env.reset()
        teacher.reset()

        ep_obs = []
        ep_actions = []

        done = False
        while not done:
            action = teacher.act(obs)
            ep_obs.append(obs["flat"].copy())
            ep_actions.append(action)

            obs, reward, done, info = env.step(action)

        all_obs.append(np.array(ep_obs, dtype=np.float32))
        all_actions.append(np.array(ep_actions, dtype=np.int64))
        all_infos.append(info)

        if info["success"]:
            successes += 1

        if verbose and (ep + 1) % 1000 == 0:
            print(f"  Collected {ep + 1}/{num_episodes} episodes, "
                  f"success rate: {successes / (ep + 1):.2%}")

    # Flatten for training
    flat_obs = np.concatenate(all_obs, axis=0)
    flat_actions = np.concatenate(all_actions, axis=0)

    dataset = {
        "observations": flat_obs,       # (N, 9) all timesteps concatenated
        "actions": flat_actions,         # (N,)
        "episode_obs": all_obs,          # list of per-episode arrays
        "episode_actions": all_actions,  # list of per-episode arrays
        "episode_infos": all_infos,
        "num_episodes": num_episodes,
        "total_steps": len(flat_obs),
        "success_rate": successes / num_episodes,
    }

    if verbose:
        print(f"\nDataset collected:")
        print(f"  Episodes: {num_episodes}")
        print(f"  Total timesteps: {len(flat_obs)}")
        print(f"  Success rate: {dataset['success_rate']:.2%}")
        print(f"  Action distribution: {np.bincount(flat_actions, minlength=NUM_ACTIONS) / len(flat_actions)}")

    return dataset


if __name__ == "__main__":
    dataset = collect_episodes(num_episodes=5000)
    np.savez(
        "demo_dataset.npz",
        observations=dataset["observations"],
        actions=dataset["actions"],
    )
    print(f"\nSaved dataset to demo_dataset.npz")