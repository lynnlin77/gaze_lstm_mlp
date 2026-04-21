"""
Tabletop Object Disambiguation Environment for Gaze Control.

- 3 objects, 1 target per episode
- 5 discrete actions: Look_Human, Look_Obj1, Look_Obj2, Look_Obj3, Maintain
- Human gaze = noisy oracle (configurable noise level)
- Episode ends on correct sustained fixation (3 steps) or max_steps
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


ACTION_LOOK_HUMAN = 0
ACTION_LOOK_OBJ1 = 1
ACTION_LOOK_OBJ2 = 2
ACTION_LOOK_OBJ3 = 3
ACTION_MAINTAIN = 4

ACTION_NAMES = ["Look_Human", "Look_Obj1", "Look_Obj2", "Look_Obj3", "Maintain"]
NUM_ACTIONS = 5
NUM_OBJECTS = 3


@dataclass
class EnvConfig:
    num_objects: int = 3
    max_steps: int = 1000
    human_gaze_accuracy: float = 0.95  
    sustain_threshold: int = 3         
    time_penalty: float = -0.01
    success_reward: float = 1.0
    wrong_fixation_penalty: float = -0.05


class GazeEnv:

    def __init__(self, config: Optional[EnvConfig] = None):
        self.config = config or EnvConfig()
        self.rng = np.random.default_rng()
        self.reset()

    def seed(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def reset(self) -> dict:
        """Reset environment. Returns initial observation."""
        self.target = self.rng.integers(0, self.config.num_objects)
        self.current_fixation = ACTION_LOOK_HUMAN 
        self.step_count = 0
        self.sustain_count = 0  # consecutive steps fixating on correct target
        self.done = False

        return self._get_obs()

    def _get_human_gaze(self) -> np.ndarray:
        """Generate noisy oracle human gaze signal (one-hot over objects+noise)."""
        # 4-dim one-hot: [obj1, obj2, obj3, noise/none]
        gaze = np.zeros(self.config.num_objects + 1, dtype=np.float32)

        if self.rng.random() < self.config.human_gaze_accuracy:
            # Correct: points to target
            gaze[self.target] = 1.0
        else:
            wrong_targets = [i for i in range(self.config.num_objects) if i != self.target]
            choice = self.rng.choice(wrong_targets)
            gaze[choice] = 1.0

        return gaze

    def _get_fixation_onehot(self) -> np.ndarray:
        """Current fixation as one-hot (5-dim: human + 3 objects + maintain-same)."""
        fix = np.zeros(NUM_ACTIONS, dtype=np.float32)
        fix[self.current_fixation] = 1.0
        return fix

    def _get_obs(self) -> dict:
        """
        Observation:
          - human_gaze: (4,) one-hot over [obj1, obj2, obj3, noise]
          - current_fixation: (5,) one-hot over actions
          - flat: (9,) concatenated for model input
        """
        human_gaze = self._get_human_gaze()
        fixation = self._get_fixation_onehot()
        return {
            "human_gaze": human_gaze,
            "current_fixation": fixation,
            "flat": np.concatenate([human_gaze, fixation]),
        }

    def step(self, action: int) -> Tuple[dict, float, bool, dict]:
        """
        Take a gaze action.
        Returns: (obs, reward, done, info)
        """
        assert 0 <= action < NUM_ACTIONS, f"Invalid action {action}"
        assert not self.done, "Episode already done, call reset()"

        self.step_count += 1

        # Update fixation
        if action == ACTION_MAINTAIN:
            pass  # keep current fixation
        else:
            self.current_fixation = action

        # Check if fixating on correct target object
        # Target object i maps to action i+1 (since action 0 = look_human)
        correct_action = self.target + 1  # ACTION_LOOK_OBJ{target+1}
        is_correct_fixation = (self.current_fixation == correct_action)

        if is_correct_fixation:
            self.sustain_count += 1
        else:
            self.sustain_count = 0

        # Compute reward
        reward = self.config.time_penalty

        # Check termination
        info = {"success": False, "steps": self.step_count}

        if self.sustain_count >= self.config.sustain_threshold:
            reward += self.config.success_reward
            self.done = True
            info["success"] = True
        elif self.step_count >= self.config.max_steps:
            self.done = True
            info["success"] = False

        # Small penalty for wrong sustained fixation on an object
        if not is_correct_fixation and self.current_fixation != ACTION_LOOK_HUMAN:
            reward += self.config.wrong_fixation_penalty

        obs = self._get_obs()
        return obs, reward, self.done, info

    def get_target(self) -> int:
        return self.target


def test_env():
    env = GazeEnv()
    obs = env.reset()
    print(f"Target: Obj{env.target + 1}")
    print(f"Initial obs flat shape: {obs['flat'].shape}")
    print(f"Human gaze: {obs['human_gaze']}")
    print(f"Fixation: {obs['current_fixation']}")

    total_reward = 0
    for t in range(20):
        # Simple policy: follow human gaze
        gaze = obs["human_gaze"]
        gaze_target = np.argmax(gaze[:3])  # which object human is looking at
        action = gaze_target + 1  # map to Look_Obj action
        obs, reward, done, info = env.step(action)
        total_reward += reward
        print(f"  t={t}: action={ACTION_NAMES[action]}, reward={reward:.3f}, done={done}, info={info}")
        if done:
            break

    print(f"Total reward: {total_reward:.3f}")


if __name__ == "__main__":
    test_env()