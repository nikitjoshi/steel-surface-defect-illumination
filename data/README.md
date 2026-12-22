# Data

The dataset is **not** stored in this repository. Download **NEU-CLS** (also called the NEU surface defect
database, image-only classification version) and place the images here:

```
data/NEU-CLS/
    Cr_1.bmp ... Cr_300.bmp      crazing
    In_1.bmp ... In_300.bmp      inclusion
    Pa_1.bmp ... Pa_300.bmp      patches
    PS_1.bmp ... PS_300.bmp      pitted surface
    RS_1.bmp ... RS_300.bmp      rolled-in scale
    Sc_1.bmp ... Sc_300.bmp      scratches
```

* 1,800 grayscale images, 200 x 200 px, 6 classes, 300 images per class.
* Official page (Northeastern University): https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/
* Also available on Kaggle as "NEU surface defect database". Other mirrors name files `crazing_1.jpg` or put
  each class in its own folder: the loader (`steeldefect/data.py`) understands all of these layouts and
  searches sub-folders, so you can also pass `--data-dir /path/to/images`.
* **Terms.** The dataset belongs to its providers. Check their current conditions and cite them
  (K. Song and Y. Yan, *Applied Surface Science*, 285, 858-864, 2013). This repository does not redistribute it,
  apart from a few example images in `app/samples/` and in the figures for illustration.

## What the code checks and does with it

`python scripts/01_prepare_data.py` reads every image, converts anything non-grayscale to grayscale, skips
unlabelled files (such as `Thumbs.db`), **removes exact duplicate images before splitting** (one pair was found,
`Pa_101.bmp` and `Pa_105.bmp`, which would otherwise have landed in training and test), then makes a stratified
70/15/15 split with `random_state=42`. The split is stored in `data/splits/split_seed42.csv` and
a summary in `outputs/tables/dataset_report.json`.
