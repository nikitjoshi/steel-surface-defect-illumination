"""Step 2: example figures for the report: lighting conditions, preprocessing, augmentation.

    python scripts/02_make_example_figures.py
"""
import _common  # noqa: F401

import argparse
from pathlib import Path

import numpy as np
import torch

from steeldefect import config as C
from steeldefect import data as D
from steeldefect.experiment import load_preprocess_params
from steeldefect.plotting import (
    plot_augmentation_examples,
    plot_illumination_examples,
    plot_preprocessing_examples,
)
from steeldefect.training import augment_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default=str(C.OUTPUT_DIR))
    args = ap.parse_args()
    out = Path(args.out_dir) / "figures"

    df = D.load_split(args.data_dir)
    images = D.load_images(df)
    params = load_preprocess_params(Path(args.out_dir))

    # one test image per class, shown under all lighting conditions / pipelines
    test = df[df.split == "test"]
    for cls in ("scratches", "patches"):
        i = int(test[test.label == cls].index[0])
        plot_illumination_examples(images[i], i, out / f"illumination_examples_{cls}.png")
        plot_preprocessing_examples(images[i], i, params, out / f"preprocessing_examples_{cls}.png")

    # augmentation check: flips and small rotations on training images
    tr = df[df.split == "train"]
    pick = [int(tr[tr.label == c].index[0]) for c in C.CLASS_NAMES]
    x = torch.from_numpy(images[pick]).float().div(255).unsqueeze(1)
    gen = torch.Generator().manual_seed(0)
    xa = augment_batch(x, gen)
    plot_augmentation_examples(x[:, 0].numpy(), xa[:, 0].numpy(), out / "augmentation_examples.png")
    print("Saved example figures to", out)


if __name__ == "__main__":
    main()
