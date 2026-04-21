"""
Training script for Behavioral Cloning gaze models.

Supports:
- MLP training (flat dataset, shuffled timesteps)
- LSTM training (sequential episodes, windowed sequences)
- Class-weighted cross-entropy to handle action imbalance
- Train/val split with early stopping
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from typing import Optional
import json
import os

from models import GazeMLP, GazeLSTM, count_parameters
from env import NUM_ACTIONS


# ─── Datasets ────────────────────────────────────────────────────────────────

class GazeFlatDataset(Dataset):
    """Flat (obs, action) pairs for MLP training."""

    def __init__(self, observations: np.ndarray, actions: np.ndarray):
        self.obs = torch.tensor(observations, dtype=torch.float32)
        self.actions = torch.tensor(actions, dtype=torch.long)

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        return self.obs[idx], self.actions[idx]


class GazeSequenceDataset(Dataset):
    """Windowed sequences from episodes for LSTM training."""

    def __init__(
        self,
        episode_obs: list,
        episode_actions: list,
        seq_len: int = 20,
    ):
        self.sequences = []
        self.seq_actions = []

        for ep_obs, ep_act in zip(episode_obs, episode_actions):
            T = len(ep_obs)
            if T < seq_len:
                # Pad short episodes
                pad_obs = np.zeros((seq_len - T, ep_obs.shape[1]), dtype=np.float32)
                pad_act = np.full(seq_len - T, -1, dtype=np.int64)  # -1 = ignore
                self.sequences.append(np.concatenate([pad_obs, ep_obs]))
                self.seq_actions.append(np.concatenate([pad_act, ep_act]))
            else:
                # Sliding window with stride
                stride = max(1, seq_len // 2)
                for start in range(0, T - seq_len + 1, stride):
                    self.sequences.append(ep_obs[start : start + seq_len])
                    self.seq_actions.append(ep_act[start : start + seq_len])

        self.sequences = [torch.tensor(s, dtype=torch.float32) for s in self.sequences]
        self.seq_actions = [torch.tensor(a, dtype=torch.long) for a in self.seq_actions]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.seq_actions[idx]


# ─── Training ────────────────────────────────────────────────────────────────

def compute_class_weights(actions: np.ndarray, num_classes: int = NUM_ACTIONS) -> torch.Tensor:
    """Compute inverse-frequency class weights for cross-entropy."""
    counts = np.bincount(actions, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)  # avoid division by zero
    weights = 1.0 / counts
    weights /= weights.sum()  # normalize
    weights *= num_classes     # scale so mean weight ≈ 1
    return torch.tensor(weights, dtype=torch.float32)


def train_mlp(
    dataset: dict,
    hidden_dims: list = [64, 64],
    lr: float = 1e-3,
    batch_size: int = 256,
    num_epochs: int = 50,
    val_split: float = 0.2,
    dropout: float = 0.1,
    use_class_weights: bool = True,
    patience: int = 10,
    save_path: str = "checkpoints/mlp_best.pt",
    device: str = "cpu",
) -> dict:
    """Train MLP behavioral cloning model."""

    print("=" * 60)
    print("Training GazeMLP")
    print("=" * 60)

    # Dataset
    full_dataset = GazeFlatDataset(dataset["observations"], dataset["actions"])
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Model
    obs_dim = dataset["observations"].shape[1]
    model = GazeMLP(obs_dim=obs_dim, hidden_dims=hidden_dims, dropout=dropout).to(device)
    print(f"Parameters: {count_parameters(model):,}")

    # Loss (with optional class weighting)
    if use_class_weights:
        weights = compute_class_weights(dataset["actions"]).to(device)
        print(f"Class weights: {weights.cpu().numpy().round(2)}")
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    # Training loop
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best_val_acc = 0.0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(num_epochs):
        # Train
        model.train()
        train_loss = 0.0
        for obs_batch, act_batch in train_loader:
            obs_batch, act_batch = obs_batch.to(device), act_batch.to(device)
            logits = model(obs_batch)
            loss = criterion(logits, act_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(obs_batch)

        train_loss /= train_size

        # Validate
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for obs_batch, act_batch in val_loader:
                obs_batch, act_batch = obs_batch.to(device), act_batch.to(device)
                logits = model(obs_batch)
                val_loss += criterion(logits, act_batch).item() * len(obs_batch)
                preds = logits.argmax(dim=-1)
                correct += (preds == act_batch).sum().item()
                total += len(act_batch)

        val_loss /= val_size
        val_acc = correct / total

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d}/{num_epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val Acc: {val_acc:.3%}")

        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

    # Load best model
    model.load_state_dict(torch.load(save_path, weights_only=True))
    print(f"  Best val accuracy: {best_val_acc:.3%}")

    return {"model": model, "history": history, "best_val_acc": best_val_acc}


def train_lstm(
    dataset: dict,
    seq_len: int = 20,
    hidden_dim: int = 64,
    num_layers: int = 1,
    lr: float = 1e-3,
    batch_size: int = 64,
    num_epochs: int = 50,
    val_split: float = 0.2,
    dropout: float = 0.1,
    use_class_weights: bool = True,
    patience: int = 10,
    save_path: str = "checkpoints/lstm_best.pt",
    device: str = "cpu",
) -> dict:
    """Train LSTM behavioral cloning model."""

    print("=" * 60)
    print("Training GazeLSTM")
    print("=" * 60)

    # Dataset
    full_dataset = GazeSequenceDataset(
        dataset["episode_obs"], dataset["episode_actions"], seq_len=seq_len
    )
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    print(f"  Sequence windows: {len(full_dataset)} (seq_len={seq_len})")

    # Model
    obs_dim = dataset["observations"].shape[1]
    model = GazeLSTM(
        obs_dim=obs_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    print(f"  Parameters: {count_parameters(model):,}")

    # Loss
    if use_class_weights:
        weights = compute_class_weights(dataset["actions"]).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=-1)
    else:
        criterion = nn.CrossEntropyLoss(ignore_index=-1)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    # Training loop
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best_val_acc = 0.0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(num_epochs):
        # Train
        model.train()
        train_loss = 0.0
        n_train = 0
        for obs_seq, act_seq in train_loader:
            obs_seq, act_seq = obs_seq.to(device), act_seq.to(device)
            logits, _ = model(obs_seq)  # (B, T, num_actions)

            # Reshape for cross-entropy: (B*T, num_actions) vs (B*T,)
            B, T, C = logits.shape
            loss = criterion(logits.reshape(B * T, C), act_seq.reshape(B * T))

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * B
            n_train += B

        train_loss /= n_train

        # Validate
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        n_val = 0
        with torch.no_grad():
            for obs_seq, act_seq in val_loader:
                obs_seq, act_seq = obs_seq.to(device), act_seq.to(device)
                logits, _ = model(obs_seq)
                B, T, C = logits.shape

                loss = criterion(logits.reshape(B * T, C), act_seq.reshape(B * T))
                val_loss += loss.item() * B
                n_val += B

                preds = logits.argmax(dim=-1)
                mask = act_seq != -1  # ignore padded positions
                correct += ((preds == act_seq) & mask).sum().item()
                total += mask.sum().item()

        val_loss /= max(n_val, 1)
        val_acc = correct / max(total, 1)

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1:3d}/{num_epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val Acc: {val_acc:.3%}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(torch.load(save_path, weights_only=True))
    print(f"  Best val accuracy: {best_val_acc:.3%}")

    return {"model": model, "history": history, "best_val_acc": best_val_acc}