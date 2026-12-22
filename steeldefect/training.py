"""Training loop, augmentation and checkpoint helpers."""
from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from . import config as C
from .models import build_model, count_parameters


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class TrainConfig:
    model: str = "custom_cnn"
    pipeline: str = "P0"
    seed: int = 0
    epochs: int = C.EPOCHS
    batch_size: int = C.BATCH_SIZE
    lr: float | None = None
    weight_decay: float = C.WEIGHT_DECAY
    patience: int = C.PATIENCE
    img_size: int = C.IMG_SIZE
    finetune: str = "all"
    augment: bool = True
    train_illumination: bool = False  # optional Experiment D

    def learning_rate(self) -> float:
        return self.lr if self.lr is not None else C.LEARNING_RATES[self.model]


# --------------------------------------------------------------------------- #
# Augmentation: small rotations + flips, TRAINING images only
# --------------------------------------------------------------------------- #
def augment_batch(x: torch.Tensor, gen: torch.Generator, max_deg: float = C.MAX_ROTATION_DEG) -> torch.Tensor:
    """Random horizontal / vertical flips and a rotation of up to +-max_deg degrees.

    x is (B, 1, H, W) in [0, 1]. Reflection padding avoids black corners. No
    brightness or contrast changes are used because lighting is the studied factor.
    """
    b = x.size(0)
    x = x.clone()
    hflip = torch.rand(b, generator=gen) < 0.5
    vflip = torch.rand(b, generator=gen) < 0.5
    if hflip.any():
        x[hflip] = x[hflip].flip(-1)
    if vflip.any():
        x[vflip] = x[vflip].flip(-2)
    ang = (torch.rand(b, generator=gen) * 2 - 1) * max_deg * math.pi / 180.0
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = cos, -sin
    theta[:, 1, 0], theta[:, 1, 1] = sin, cos
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid.to(x.dtype), mode="bilinear", padding_mode="reflection", align_corners=False)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def to_tensor(arr_u8: np.ndarray) -> torch.Tensor:
    """uint8 (N, H, W) -> uint8 tensor (N, 1, H, W). Converted to float per batch."""
    return torch.from_numpy(arr_u8).unsqueeze(1)


@torch.no_grad()
def predict_probs(model: nn.Module, x_u8: torch.Tensor, device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x_u8), batch_size):
        xb = x_u8[i : i + batch_size].to(device).float() / 255.0
        out.append(F.softmax(model(xb), dim=1).cpu())
    return torch.cat(out).numpy()


def _evaluate(model, x_u8, y, device, loss_fn):
    y = np.asarray(y, dtype=np.int64)
    probs = predict_probs(model, x_u8, device)
    pred = probs.argmax(1)
    loss = float(loss_fn(torch.log(torch.from_numpy(probs).clamp_min(1e-9)), torch.from_numpy(y)))
    acc = float((pred == y).mean())
    f1 = float(f1_score(y, pred, average="macro", zero_division=0))
    return loss, acc, f1


# --------------------------------------------------------------------------- #
# Main training function
# --------------------------------------------------------------------------- #
def train_model(
    cfg: TrainConfig,
    x_train: torch.Tensor,
    y_train: np.ndarray,
    x_val: torch.Tensor,
    y_val: np.ndarray,
    train_epoch_fn=None,
    log=print,
):
    """Train one model and return (best model, history DataFrame, info dict).

    x_* are uint8 tensors (N, 1, H, W); y_* are integer class indices.
    Early stopping and the saved weights follow the CLEAN validation loss.
    train_epoch_fn(epoch) -> uint8 tensor lets Experiment D rebuild the training
    images each epoch with random lighting; by default the clean images are used.
    """
    set_seed(cfg.seed)
    device = get_device()
    model = build_model(cfg.model, len(C.CLASS_NAMES), finetune=cfg.finetune).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.learning_rate(), weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    ce = nn.CrossEntropyLoss()
    nll = nn.NLLLoss()  # for evaluation from log-probabilities

    gen = torch.Generator().manual_seed(cfg.seed)  # batch order and augmentation
    y_train_t = torch.from_numpy(y_train).long()
    n = len(x_train)

    best = {"loss": float("inf"), "state": None, "epoch": -1}
    history, bad_epochs = [], 0
    t0 = time.time()

    for epoch in range(1, cfg.epochs + 1):
        xs = train_epoch_fn(epoch) if train_epoch_fn is not None else x_train
        model.train()
        perm = torch.randperm(n, generator=gen)
        run_loss, run_correct, seen = 0.0, 0, 0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            if len(idx) < 2:  # BatchNorm needs more than one sample
                continue
            xb = xs[idx].float() / 255.0
            if cfg.augment:
                xb = augment_batch(xb, gen)
            xb, yb = xb.to(device), y_train_t[idx].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = ce(logits, yb)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(idx)
            run_correct += (logits.argmax(1) == yb).sum().item()
            seen += len(idx)

        val_loss, val_acc, val_f1 = _evaluate(model, x_val, y_val, device, nll)
        sched.step(val_loss)
        row = {
            "epoch": epoch,
            "train_loss": run_loss / seen,
            "train_acc": run_correct / seen,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_f1,
            "lr": opt.param_groups[0]["lr"],
            "seconds": time.time() - t0,
        }
        history.append(row)
        log(
            f"  epoch {epoch:02d}  train loss {row['train_loss']:.3f} acc {row['train_acc']:.3f}"
            f" | val loss {val_loss:.3f} acc {val_acc:.3f} f1 {val_f1:.3f}  ({row['seconds']:.0f}s)"
        )

        if val_loss < best["loss"] - 1e-4:
            best.update(loss=val_loss, state=copy.deepcopy(model.state_dict()), epoch=epoch)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                log(f"  early stopping at epoch {epoch} (best epoch {best['epoch']})")
                break

    model.load_state_dict(best["state"])
    info = {
        "best_epoch": best["epoch"],
        "best_val_loss": best["loss"],
        "epochs_run": len(history),
        "train_seconds": time.time() - t0,
        "device": str(device),
        "parameters": count_parameters(model),
        "config": asdict(cfg),
    }
    return model, pd.DataFrame(history), info


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def save_checkpoint(path, model: nn.Module, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)
