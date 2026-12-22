"""Image preprocessing pipelines.

P0  no preprocessing (baseline)
P1  CLAHE (contrast-limited adaptive histogram equalisation)
P2  Multi-scale Retinex, grayscale version (no colour restoration)

Every function takes and returns a uint8 grayscale image.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import config as C


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    return op.apply(img)


def multiscale_retinex(img: np.ndarray, sigmas=(15, 50, 150), n_std: float = 2.5) -> np.ndarray:
    """MSR(x) = mean over scales of [log I(x) - log (G_sigma * I)(x)].

    Gain/offset step: the result is centred on mid-gray and scaled so that
    +-n_std standard deviations of the image map to the 0..255 range (values
    beyond that are clipped). No colour restoration (the images are grayscale).
    """
    f = img.astype(np.float32) + 1.0
    msr = np.zeros_like(f)
    for s in sigmas:
        blur = cv2.GaussianBlur(f, (0, 0), float(s), borderType=cv2.BORDER_REFLECT)
        msr += np.log(f) - np.log(blur)
    msr /= len(sigmas)
    z = (msr - msr.mean()) / (msr.std() + 1e-6)
    out = np.clip(0.5 + z / (2.0 * n_std), 0.0, 1.0) * 255.0
    return out.round().astype(np.uint8)


def apply_pipeline(img: np.ndarray, pipeline: str, params: dict | None = None) -> np.ndarray:
    params = {**C.DEFAULT_PREPROCESS_PARAMS[pipeline], **(params or {})}
    if pipeline == "P0":
        return img
    if pipeline == "P1":
        return clahe(img, params["clip_limit"], params["tile_grid"])
    if pipeline == "P2":
        return multiscale_retinex(img, params["sigmas"], params["n_std"])
    raise ValueError(f"Unknown pipeline: {pipeline}")


def resize(img: np.ndarray, size: int) -> np.ndarray:
    interp = cv2.INTER_AREA if size < min(img.shape[:2]) else cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=interp)


def prepare_images(
    images: np.ndarray,
    pipeline: str,
    size: int,
    params: dict | None = None,
    condition: str = "clean",
    indices: np.ndarray | None = None,
) -> np.ndarray:
    """Lighting condition -> preprocessing -> resize.  Returns uint8 (N, size, size).

    `indices` are the stable global image numbers (row positions in the sorted
    dataset table) that seed the lighting simulation, so a given image always
    gets the same gradient / shadow / glare whatever the split or pipeline.

    Order follows the proposal: lighting is added to the original image, then the
    chosen preprocessing is applied, then the image is resized for the network.
    """
    from .illumination import apply_condition

    if indices is None:
        indices = np.arange(len(images))
    out = np.empty((len(images), size, size), dtype=np.uint8)
    for i, im in enumerate(images):
        lit = apply_condition(im, condition, int(indices[i]))
        out[i] = resize(apply_pipeline(lit, pipeline, params), size)
    return out
