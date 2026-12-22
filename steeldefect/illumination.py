"""Simulated uneven illumination: gradient, shadow and glare.

All functions take and return uint8 grayscale images. The random choices are
reproducible: they come from a generator seeded with (seed, image index,
condition), so the same test image always receives the same lighting change.
"""
from __future__ import annotations

import numpy as np

from . import config as C


def _rng(image_index: int, condition: str, seed: int = C.ILLUMINATION_SEED) -> np.random.Generator:
    cond_idx = C.CONDITIONS.index(condition)
    return np.random.default_rng([seed, int(image_index), cond_idx])


def _grid(h: int, w: int):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return xx / max(w - 1, 1), yy / max(h - 1, 1)  # both in [0, 1]


def gradient(img: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Brightness falls steadily from 1.0 to (1 - strength) along a random direction."""
    h, w = img.shape
    x, y = _grid(h, w)
    theta = rng.uniform(0, 2 * np.pi)
    proj = (x - 0.5) * np.cos(theta) + (y - 0.5) * np.sin(theta)
    t = (proj - proj.min()) / (proj.max() - proj.min() + 1e-8)  # 0..1 across the image
    factor = 1.0 - strength * t
    return np.clip(img.astype(np.float32) * factor, 0, 255).round().astype(np.uint8)


def shadow(img: np.ndarray, strength: float, edge_sigma: float, rng: np.random.Generator) -> np.ndarray:
    """A darker region with a soft edge (half-plane at a random angle and offset)."""
    h, w = img.shape
    x, y = _grid(h, w)
    theta = rng.uniform(0, 2 * np.pi)
    offset = rng.uniform(-0.2, 0.2)  # moves the edge away from the centre
    dist = (x - 0.5) * np.cos(theta) + (y - 0.5) * np.sin(theta) - offset
    mask = 1.0 / (1.0 + np.exp(-dist / max(edge_sigma, 1e-3)))  # 0 (lit) -> 1 (shadow)
    factor = 1.0 - strength * mask
    return np.clip(img.astype(np.float32) * factor, 0, 255).round().astype(np.uint8)


def glare(img: np.ndarray, strength: float, radius: float, rng: np.random.Generator) -> np.ndarray:
    """A bright Gaussian spot added to the image; pixel values clip at 255."""
    h, w = img.shape
    x, y = _grid(h, w)
    cx, cy = rng.uniform(0.2, 0.8, size=2)
    sigma = radius
    spot = np.exp(-(((x - cx) ** 2) + ((y - cy) ** 2)) / (2 * sigma**2))
    out = img.astype(np.float32) + strength * 255.0 * spot
    return np.clip(out, 0, 255).round().astype(np.uint8)


def apply_condition(img: np.ndarray, condition: str, image_index: int) -> np.ndarray:
    """Apply one named lighting condition ('clean' returns the image unchanged)."""
    if condition == "clean":
        return img
    p = C.ILLUMINATION_PARAMS[condition]
    rng = _rng(image_index, condition)
    if p["kind"] == "gradient":
        return gradient(img, p["strength"], rng)
    if p["kind"] == "shadow":
        return shadow(img, p["strength"], p["edge_sigma"], rng)
    if p["kind"] == "glare":
        return glare(img, p["strength"], p["radius"], rng)
    raise ValueError(f"Unknown condition: {condition}")


def apply_condition_batch(images: np.ndarray, condition: str, indices: np.ndarray | None = None) -> np.ndarray:
    if indices is None:
        indices = np.arange(len(images))
    return np.stack([apply_condition(im, condition, int(indices[i])) for i, im in enumerate(images)])


def random_condition(img: np.ndarray, image_index: int, rng: np.random.Generator) -> np.ndarray:
    """Pick one of the 7 conditions at random (used by the optional Experiment D)."""
    cond = C.CONDITIONS[int(rng.integers(len(C.CONDITIONS)))]
    return apply_condition(img, cond, image_index + int(rng.integers(1_000_000)))
