"""Loading a saved model and classifying a single image (used by the web app)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .illumination import apply_condition
from .models import build_model
from .preprocessing import apply_pipeline, resize


def load_checkpoint(path: str | Path, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    meta = ckpt["meta"]
    model = build_model(meta["model"], len(meta["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, meta


def prepare_single(img_u8: np.ndarray, pipeline: str, size: int, params: dict | None = None,
                   condition: str = "clean", image_index: int = 0) -> np.ndarray:
    lit = apply_condition(img_u8, condition, image_index)
    return resize(apply_pipeline(lit, pipeline, params), size)


@torch.no_grad()
def classify(model, meta: dict, img_u8: np.ndarray, pipeline: str | None = None,
             params: dict | None = None, condition: str = "clean", device: str = "cpu"):
    """Return (probabilities as array, processed image shown to the network)."""
    pipeline = pipeline or meta.get("pipeline", "P0")
    params = params if params is not None else meta.get("pipeline_params", {})
    proc = prepare_single(img_u8, pipeline, meta["img_size"], params, condition)
    x = torch.from_numpy(proc).float().div(255.0)[None, None].to(device)
    probs = F.softmax(model(x), dim=1)[0].cpu().numpy()
    return probs, proc
