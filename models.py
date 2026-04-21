"""
Behavioral Cloning Models for Gaze Control.

Two architectures:
1. GazeMLP  - feedforward, single-step prediction
2. GazeLSTM - recurrent, sequence-based prediction (captures temporal patterns)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class GazeMLP(nn.Module):
    """
    MLP policy for gaze action prediction.

    Input: (batch, obs_dim=9) — [human_gaze(4) + current_fixation(5)]
    Output: (batch, num_actions=5) — logits over gaze actions
    """

    def __init__(
        self,
        obs_dim: int = 9,
        num_actions: int = 5,
        hidden_dims: list = [64, 64],
        dropout: float = 0.1,
    ):
        super().__init__()

        layers = []
        in_dim = obs_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, num_actions))

        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Returns action logits."""
        return self.net(obs)

    def predict(self, obs: torch.Tensor) -> torch.Tensor:
        """Returns action probabilities."""
        return F.softmax(self.forward(obs), dim=-1)

    def get_action(self, obs: torch.Tensor, deterministic: bool = False) -> int:
        """Get single action for rollout."""
        with torch.no_grad():
            probs = self.predict(obs.unsqueeze(0)).squeeze(0)
            if deterministic:
                return probs.argmax().item()
            else:
                return torch.multinomial(probs, 1).item()


class GazeLSTM(nn.Module):
    """
    LSTM policy for gaze action prediction from observation sequences.

    Captures temporal patterns: fixation duration, gaze switching rhythm.

    Input: (batch, seq_len, obs_dim=9)
    Output: (batch, seq_len, num_actions=5) — logits at each timestep
    """

    def __init__(
        self,
        obs_dim: int = 9,
        num_actions: int = 5,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=obs_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_actions),
        )

        self._hidden = None

    def forward(
        self,
        obs_seq: torch.Tensor,
        hidden: Optional[tuple] = None,
    ) -> tuple:
        """
        Forward pass on a sequence.

        Args:
            obs_seq: (batch, seq_len, obs_dim)
            hidden: optional (h_0, c_0) tuple

        Returns:
            logits: (batch, seq_len, num_actions)
            hidden: (h_n, c_n) for continuing rollout
        """
        lstm_out, hidden = self.lstm(obs_seq, hidden)
        logits = self.head(lstm_out)
        return logits, hidden

    def reset_hidden(self, batch_size: int = 1, device: str = "cpu"):
        """Reset hidden state for rollout."""
        self._hidden = (
            torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device),
            torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device),
        )

    def get_action(self, obs: torch.Tensor, deterministic: bool = False) -> int:
        """
        Get single action during rollout (maintains internal hidden state).
        obs: (obs_dim,)
        """
        with torch.no_grad():
            obs_seq = obs.unsqueeze(0).unsqueeze(0)  # (1, 1, obs_dim)
            logits, self._hidden = self.forward(obs_seq, self._hidden)
            probs = F.softmax(logits.squeeze(0).squeeze(0), dim=-1)
            if deterministic:
                return probs.argmax().item()
            else:
                return torch.multinomial(probs, 1).item()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick test
    mlp = GazeMLP()
    lstm = GazeLSTM()

    print(f"GazeMLP parameters: {count_parameters(mlp):,}")
    print(f"GazeLSTM parameters: {count_parameters(lstm):,}")

    # Test MLP
    obs = torch.randn(32, 9)
    logits = mlp(obs)
    print(f"MLP output shape: {logits.shape}")  # (32, 5)

    # Test LSTM
    obs_seq = torch.randn(32, 20, 9)
    logits, hidden = lstm(obs_seq)
    print(f"LSTM output shape: {logits.shape}")  # (32, 20, 5)

    # Test rollout mode
    lstm.reset_hidden(batch_size=1)
    for t in range(5):
        action = lstm.get_action(torch.randn(9))
        print(f"  LSTM rollout step {t}: action={action}")