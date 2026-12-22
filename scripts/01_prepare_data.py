"""Step 1: load NEU-CLS, check it, make the stratified split and save the report.

    python scripts/01_prepare_data.py --data-dir data/NEU-CLS
"""
import _common  # noqa: F401  (adds the repo root to sys.path)

import argparse
from pathlib import Path

from steeldefect import config as C
from steeldefect import data as D
from steeldefect.plotting import plot_class_distribution, plot_sample_grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None, help="folder with the NEU-CLS images (default: data/NEU-CLS)")
    ap.add_argument("--out-dir", default=str(C.OUTPUT_DIR))
    args = ap.parse_args()

    data_dir = D.resolve_data_dir(args.data_dir)
    print(f"Reading images from {data_dir}")
    df = D.load_split(data_dir)
    images = D.load_images(df)
    report = D.dataset_report(df, images)

    out = Path(args.out_dir)
    D.save_report(report, out / "tables" / "dataset_report.json")
    df[["image_id", "filename", "label", "label_idx", "split"]].to_csv(C.ROOT / "data" / "splits" / "split_seed42.csv", index=False)
    plot_class_distribution(df, out / "figures" / "dataset_class_distribution.png")
    plot_sample_grid(images, df, out / "figures" / "dataset_samples.png")

    print(f"Images: {report['n_images']}  shape: {report['image_shape']}  dtype: {report['dtype']}")
    print("Per class :", report["per_class_counts"])
    print("Split     :", report["split_counts"])
    print("Exact duplicates removed before the split:", report["exact_duplicates_removed_before_split"])
    if report["skipped_files"]:
        print("Skipped (no class found in name):", report["skipped_files"])
    print(f"Saved report, split file and figures to {out}")


if __name__ == "__main__":
    main()
