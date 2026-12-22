"""Dataset loading, checking and splitting for NEU-CLS.

The split is made ONCE on the original images (stratified 70/15/15). Lighting
changes are added later, so no modified copy can ever leak across subsets.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


# --------------------------------------------------------------------------- #
# Finding files and labels
# --------------------------------------------------------------------------- #
def normalise_label(text: str) -> str:
    """Lower-case letters only: 'Rolled-in_scale' -> 'rolledinscale'."""
    return re.sub(r"[^a-z]", "", text.lower())


def label_from_path(path: Path) -> tuple[str | None, int | None]:
    """Return (class name, image number) from a file path, or (None, None).

    Works for 'Cr_1.bmp', 'PS_214.bmp', 'crazing_17.jpg' and for layouts that
    keep one folder per class ('.../crazing/img_17.png').
    """
    stem = path.stem
    m = re.match(r"^(.*?)[_\-\s]*(\d+)$", stem)
    prefix, number = (m.group(1), int(m.group(2))) if m else (stem, None)

    for candidate in (normalise_label(prefix), normalise_label(path.parent.name)):
        if candidate in C.CLASS_ALIASES:
            return C.CLASS_ALIASES[candidate], number
    return None, number


def find_images(data_dir: Path) -> list[Path]:
    data_dir = Path(data_dir)
    files = [
        p
        for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in C.IMAGE_EXTENSIONS
    ]
    return sorted(files)


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Use the given folder, else data/NEU-CLS, else look inside /kaggle/input."""
    if data_dir:
        p = Path(data_dir)
        if p.exists():
            return p
        raise FileNotFoundError(f"Data folder not found: {p}")
    if C.DEFAULT_DATA_DIR.exists():
        return C.DEFAULT_DATA_DIR
    kaggle = Path("/kaggle/input")
    if kaggle.exists():
        # pick the sub-folder that holds the most recognisable images
        best, best_n = None, 0
        for sub in [kaggle] + [d for d in kaggle.rglob("*") if d.is_dir()]:
            n = sum(
                1
                for f in sub.glob("*")
                if f.suffix.lower() in C.IMAGE_EXTENSIONS and label_from_path(f)[0]
            )
            if n > best_n:
                best, best_n = sub, n
        if best is not None and best_n >= 600:
            return best
        if kaggle.exists():
            return kaggle
    raise FileNotFoundError(
        "NEU-CLS images not found. Put them in data/NEU-CLS/ or pass --data-dir "
        "(see data/README.md)."
    )


# --------------------------------------------------------------------------- #
# Reading images and building the table
# --------------------------------------------------------------------------- #
def read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)  # also converts colour files
    if img is None:
        raise IOError(f"Could not read image (corrupted?): {path}")
    return img


def scan_dataset(data_dir: Path) -> pd.DataFrame:
    """One row per usable image: path, label, number. Unlabelled files are skipped."""
    rows = []
    skipped = []
    for p in find_images(data_dir):
        label, number = label_from_path(p)
        if label is None:
            skipped.append(str(p))
            continue
        rows.append({"path": str(p), "filename": p.name, "label": label, "number": number})
    if not rows:
        raise RuntimeError(f"No labelled images found under {data_dir}")
    df = pd.DataFrame(rows)
    df.attrs["skipped"] = skipped
    # canonical id makes the split independent of file extension / mirror layout
    df["number"] = df["number"].fillna(df.groupby("label").cumcount() + 1).astype(int)
    df["image_id"] = df["label"] + "_" + df["number"].astype(str).str.zfill(4)
    df = df.drop_duplicates("image_id").sort_values("image_id").reset_index(drop=True)
    df["label_idx"] = df["label"].map({c: i for i, c in enumerate(C.CLASS_NAMES)})
    return df


def make_split(df: pd.DataFrame, seed: int = C.SPLIT_SEED) -> pd.DataFrame:
    """Stratified train/val/test split made on the original images only."""
    df = df.copy()
    idx = np.arange(len(df))
    train_idx, rest_idx = train_test_split(
        idx,
        test_size=C.VAL_FRACTION + C.TEST_FRACTION,
        stratify=df["label_idx"],
        random_state=seed,
    )
    val_idx, test_idx = train_test_split(
        rest_idx,
        test_size=C.TEST_FRACTION / (C.VAL_FRACTION + C.TEST_FRACTION),
        stratify=df["label_idx"].iloc[rest_idx],
        random_state=seed,
    )
    df["split"] = ""
    df.loc[df.index[train_idx], "split"] = "train"
    df.loc[df.index[val_idx], "split"] = "val"
    df.loc[df.index[test_idx], "split"] = "test"
    return df


def check_no_overlap(df: pd.DataFrame) -> None:
    """Guard against leakage: every image id is in exactly one split."""
    sets = {s: set(df.loc[df.split == s, "image_id"]) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]), "train/val overlap"
    assert not (sets["train"] & sets["test"]), "train/test overlap"
    assert not (sets["val"] & sets["test"]), "val/test overlap"
    assert sum(len(v) for v in sets.values()) == len(df), "some images have no split"


def drop_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove images whose pixels are identical to an earlier image (first one is kept).

    An exact duplicate that landed in both training and test data would be a
    small data leak, so duplicates are removed BEFORE the split is made.
    """
    hashes = [hashlib.md5(read_gray(Path(p)).tobytes()).hexdigest() for p in df["path"]]
    dup = pd.Series(hashes, index=df.index).duplicated(keep="first")
    dropped = df.loc[dup, "image_id"].tolist()
    out = df.loc[~dup].reset_index(drop=True)
    out.attrs.update(df.attrs)
    out.attrs["dropped_duplicates"] = dropped
    return out


def load_split(data_dir: str | Path | None = None, seed: int = C.SPLIT_SEED,
               drop_duplicates: bool = True) -> pd.DataFrame:
    df = scan_dataset(resolve_data_dir(data_dir))
    if drop_duplicates:
        df = drop_exact_duplicates(df)
    df = make_split(df, seed)
    check_no_overlap(df)
    return df


def load_images(df: pd.DataFrame) -> np.ndarray:
    """All images of a table as one uint8 array (N, 200, 200)."""
    imgs = [read_gray(Path(p)) for p in df["path"]]
    shapes = {im.shape for im in imgs}
    if len(shapes) != 1:
        # resize to the most common size so that the array is rectangular
        target = max(shapes, key=lambda s: sum(im.shape == s for im in imgs))
        imgs = [cv2.resize(im, (target[1], target[0]), interpolation=cv2.INTER_AREA) for im in imgs]
    return np.stack(imgs).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Dataset report (used by 01_prepare_data.py and the proposal)
# --------------------------------------------------------------------------- #
def dataset_report(df: pd.DataFrame, images: np.ndarray) -> dict:
    hashes = [hashlib.md5(im.tobytes()).hexdigest() for im in images]
    dup_groups = pd.Series(hashes).value_counts()
    report = {
        "n_images": int(len(df)),
        "image_shape": list(images.shape[1:]),
        "dtype": str(images.dtype),
        "classes": C.CLASS_NAMES,
        "per_class_counts": df["label"].value_counts().reindex(C.CLASS_NAMES).astype(int).to_dict(),
        "split_counts": df["split"].value_counts().reindex(["train", "val", "test"]).astype(int).to_dict(),
        "split_per_class": (
            df.groupby(["split", "label"]).size().unstack(fill_value=0).reindex(["train", "val", "test"]).to_dict("index")
        ),
        "exact_duplicate_images_remaining": int((dup_groups[dup_groups > 1] - 1).sum()),
        "exact_duplicates_removed_before_split": df.attrs.get("dropped_duplicates", []),
        "skipped_files": df.attrs.get("skipped", []),
        "pixel_mean": float(images.mean()),
        "pixel_std": float(images.std()),
        "per_class_mean_brightness": {
            c: float(images[(df["label"] == c).values].mean()) for c in C.CLASS_NAMES
        },
        "split_seed": C.SPLIT_SEED,
    }
    return report


def save_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
