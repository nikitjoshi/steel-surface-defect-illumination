"""Step 7: copy one test image per class into app/samples for the Streamlit demo.

    python scripts/07_make_app_samples.py

The images come from the test split. Check the dataset terms before publishing them
(see data/README.md); delete app/samples if you prefer not to include any image.
"""
import _common  # noqa: F401

import cv2

from steeldefect import config as C
from steeldefect.data import load_images, load_split, resolve_data_dir

OUT = C.ROOT / "app" / "samples"


def main():
    data_dir = resolve_data_dir(None)
    df = load_split(data_dir, C.SPLIT_SEED)
    images = load_images(df)
    OUT.mkdir(parents=True, exist_ok=True)
    test = df[df["split"] == "test"]
    for cls in C.CLASS_NAMES:
        row = test[test["label"] == cls].iloc[0]
        i = df.index.get_loc(row.name)
        path = OUT / f"sample_{cls}.png"
        cv2.imwrite(str(path), images[i])
        print("wrote", path.name)


if __name__ == "__main__":
    main()
