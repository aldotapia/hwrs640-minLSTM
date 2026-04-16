"""Training loop and callbacks for hwrs640-minLSTM."""

from __future__ import annotations

import os
from pathlib import Path

import click
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from utils import kge as _kge
from utils import timed
from visualization import plot_kge_history, plot_loss_history


class EarlyStopping:
    """Stop training when val loss has not improved for `patience` epochs.

    Args:
        patience: Number of epochs to wait for improvement before stopping.
        min_delta: Minimum improvement required to reset the counter.
    """

    def __init__(self, patience: int = 10, min_delta: float = 1e-6):
        self.patience = patience
        self.min_delta = min_delta
        self._best = float("inf")
        self._counter = 0

    def step(self, val_loss: float) -> bool:
        """Advance one epoch; return True when training should stop."""
        if val_loss < self._best - self.min_delta:
            self._best = val_loss
            self._counter = 0
        else:
            self._counter += 1
        return self._counter >= self.patience

    def reset(self) -> None:
        """Reset the counter and best loss to initial state."""
        self._best = float("inf")
        self._counter = 0


class ModelCheckpoint:
    """Save the model state dict whenever val loss improves.

    Args:
        path: Path to save the model state dict.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._best = float("inf")

    @property
    def best_loss(self) -> float:
        """Best validation loss seen so far."""
        return self._best

    def step(self, model: nn.Module, val_loss: float) -> bool:
        """Save checkpoint if val_loss improved; return True when saved."""
        if val_loss < self._best:
            self._best = val_loss
            self.path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), self.path)
            return True
        return False

    def load_best(self, model: nn.Module, device: torch.device) -> nn.Module:
        """Load the best saved weights into model and return it."""
        model.load_state_dict(torch.load(self.path, map_location=device))
        return model


class KGELogger:
    """Compute Kling-Gupta Efficiency on the validation set after each epoch."""

    def __init__(self):
        self.history: list[float] = []

    @staticmethod
    def compute(obs: np.ndarray, sim: np.ndarray) -> float:
        """Compute KGE for one (obs, sim) pair."""
        return _kge(obs, sim)

    def step(self, model: nn.Module, dataloader: DataLoader,
             device: torch.device, output_len: int) -> float:
        """Run inference on dataloader, compute KGE, append to history, and return it."""
        obs, sim = _predict(model, dataloader, device, output_len)
        kge_val = self.compute(obs, sim)
        self.history.append(kge_val)
        return kge_val


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    output_len: int,
    debug: bool = False,
) -> float:
    """Train the model for one epoch.

    Args:
        model: The model to train.
        dataloader: The dataloader to train on.
        optimizer: The optimizer to use.
        criterion: The criterion to use.
        device: The device to train on.
        output_len: The length of the output.
        debug: Whether to print per-batch progress messages.

    Returns:
        The average loss for the epoch.
    """
    model.train()
    total_loss = 0.0
    for i, (x_batch, y_batch) in enumerate(dataloader):
        if debug:
            click.echo(f"Training on batch {i + 1} of {len(dataloader)}...")
        x_batch = x_batch.to(device)
        y_batch = y_batch[:, -output_len:].unsqueeze(-1).to(device)

        optimizer.zero_grad()
        pred = model(x_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x_batch.size(0)
    return total_loss / len(dataloader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    output_len: int,
) -> float:
    """Evaluate the model on the validation set.

    Args:
        model: The model to evaluate.
        dataloader: The dataloader to evaluate on.
        criterion: The criterion to use.
        device: The device to evaluate on.
        output_len: The length of the output.

    Returns:
        The average loss for the validation set.
    """
    model.eval()
    total_loss = 0.0
    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch[:, -output_len:].unsqueeze(-1).to(device)

        pred = model(x_batch)
        loss = criterion(pred, y_batch)
        total_loss += loss.item() * x_batch.size(0)

    return total_loss / len(dataloader.dataset)


@torch.no_grad()
def _predict(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    output_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a dataloader and return concatenated (obs, sim) arrays.

    Args:
        model: The model to predict with.
        dataloader: The dataloader to predict on.
        device: The device to predict on.
        output_len: The length of the output.

    Returns:
        A tuple of the observed and simulated values.
    """
    model.eval()
    all_obs, all_sim = [], []
    for x_batch, y_batch in dataloader:
        sim = model(x_batch.to(device)).squeeze(-1).cpu().numpy()
        obs = y_batch[:, -output_len:].numpy()
        all_obs.append(obs)
        all_sim.append(sim)
    return np.concatenate(all_obs).ravel(), np.concatenate(all_sim).ravel()


def train(
    model: nn.Module,
    dataloaders: dict,
    config: dict,
    device: torch.device,
    debug: bool = False,
) -> nn.Module:
    """
    Full training loop with EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, and KGE logging.

    Args:
        model: The model to train.
        dataloaders: Dict with keys 'train', 'val', 'test'.
        config: The configuration dict.
        device: The device to train on.
        debug: Whether to print debug messages.

    Returns:
        The trained model with best weights loaded.
    """
    t_cfg  = config["training"]
    m_cfg  = config["model"]
    cb_cfg = config.get("callbacks", {})
    o_cfg  = config.get("outputs", {})
    output_len: int = m_cfg["output_len"]

    out_dir = Path(o_cfg.get("dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save normalization stats so eval.py can load them without rebuilding the train dataset
    train_ds = dataloaders["train"].dataset
    if hasattr(train_ds, "mean"):
        torch.save(
            {
                "mean":      train_ds.mean,
                "std":       train_ds.std,
                "attr_mean": train_ds.attr_mean,
                "attr_std":  train_ds.attr_std,
            },
            out_dir / o_cfg.get("norm_stats", "norm_stats.pt"),
        )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=t_cfg["learning_rate"],
        weight_decay=t_cfg["weight_decay"],
    )
    criterion = nn.MSELoss()

    es_cfg = cb_cfg.get("early_stopping", {})
    early_stopping = EarlyStopping(
        patience=es_cfg.get("patience", 10),
        min_delta=es_cfg.get("min_delta", 1e-6),
    )

    checkpoint = ModelCheckpoint(
        path=out_dir / o_cfg.get("model", "best_model.pt"),
    )

    lr_cfg = cb_cfg.get("reduce_lr_on_plateau", {})
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=lr_cfg.get("factor", 0.5),
        patience=lr_cfg.get("patience", 5),
        min_lr=lr_cfg.get("min_lr", 1e-6),
    )

    kge_logger = KGELogger()
    history: list[dict] = []

    for epoch in range(1, t_cfg["epochs"] + 1):
        if debug:
            click.echo(f"Epoch {epoch:3d}/{t_cfg['epochs']} | Training...")
            click.echo("Training on training dataset...")
        train_loss, epoch_time = timed(train_one_epoch)(
            model, dataloaders["train"], optimizer, criterion, device, output_len, debug
        )
        if debug:
            click.echo("Evaluating on validation dataset...")
        val_loss = evaluate(model, dataloaders["val"], criterion, device, output_len)
        if debug:
            click.echo("Calculating KGE...")
        kge_val = kge_logger.step(model, dataloaders["val"], device, output_len)

        scheduler.step(val_loss)
        saved = checkpoint.step(model, val_loss)
        stop = early_stopping.step(val_loss)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "kge": kge_val})

        lr_now = optimizer.param_groups[0]["lr"]
        flag = " *" if saved else ""
        click.echo(
            f"Epoch {epoch:3d}/{t_cfg['epochs']} | "
            f"train: {train_loss:.6f} | val: {val_loss:.6f} | "
            f"KGE: {kge_val:.4f} | lr: {lr_now:.2e} | "
            f"time: {epoch_time:.1f}s{flag}"
        )

        if stop:
            click.echo(f"\nEarly stopping triggered (patience={early_stopping.patience})")
            break

    checkpoint.load_best(model, device)
    click.echo(f"\nRestored best checkpoint (val loss: {checkpoint.best_loss:.6f})")

    history_df = pd.DataFrame(history)

    history_path = os.path.join(out_dir, o_cfg.get("history", "history.csv"))
    loss_path    = os.path.join(out_dir, o_cfg.get("loss_plot", "loss.png"))
    kge_path     = os.path.join(out_dir, o_cfg.get("kge_plot",  "kge.png"))

    history_df.to_csv(history_path, index=False)
    plot_loss_history(history_df, str(loss_path))
    plot_kge_history(history_df,  str(kge_path))

    click.echo(
        f"History saved to {history_path}\n"
        f"Loss plot saved to {loss_path}\n"
        f"KGE plot saved to {kge_path}"
    )

    return model
