# Steel Surface Defect Recognition Under Uneven Illumination

**Group 29, Pattern Recognition** (University of Europe for Applied Sciences, Potsdam).
Team: Nikit Joshi (team lead) and Diksha Bohra. Phase 2: proposal, code development and technical implementation.

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.XXXXXXX-blue)](https://doi.org/10.5281/zenodo.XXXXXXX)

| Link | URL |
|---|---|
| GitHub repository | https://github.com/YOUR-USERNAME/steel-surface-defect-illumination |
| Kaggle notebook | KAGGLE-NOTEBOOK-LINK |
| Zenodo DOI | https://doi.org/10.5281/zenodo.XXXXXXX |

## What this project does

Steel surfaces are inspected with cameras, and defects look different under different lighting. We ask:

* **RQ1** How much does simulated uneven lighting (gradient, shadow, glare) reduce the accuracy and macro F1-score of a defect classifier?
* **RQ2** Do CLAHE contrast normalisation or Retinex illumination correction reduce that loss?
* **RQ3** Which defect classes become hardest to recognise?
* **RQ4** How does a compact custom CNN trained from scratch compare with an ImageNet-pretrained ResNet-18 (transfer learning)?

Data: the public **NEU-CLS** dataset (1,800 grayscale images, 200 x 200 px, 6 classes: crazing, inclusion, patches,
pitted surface, rolled-in scale, scratches). One exact duplicate image is removed before the split, leaving 1,799 images,
split once and stratified into 1,259 / 270 / 270 images for training / validation / test.

![workflow](docs/figures/workflow.png)

Key design rules (they prevent data leakage and keep the comparison fair):

1. The split is made on the original images only. Lighting is added afterwards, to validation and test images only; training uses clean images.
2. Lighting changes are seeded per image, so every test set can be re-created exactly.
3. Preprocessing settings (CLAHE, Retinex) and the ResNet-18 fine-tuning strategy are chosen on the validation set only.
4. The test set is used once per trained model, for the final numbers.

| Condition | Effect | Strength |
|---|---|---|
| clean | original image | |
| gradient mild / strong | brightness falls linearly across the image | 0.40 / 0.75 |
| shadow mild / strong | darkened half-plane with a soft edge | 0.40 / 0.75 |
| glare mild / strong | bright Gaussian spot, values clipped at 255 | 0.50 / 1.20 |

Preprocessing pipelines: **P0** none, **P1** CLAHE, **P2** multi-scale Retinex. Models: **custom CNN** (4 conv blocks, 389,862 parameters),
**ResNet-18** (ImageNet weights, fine-tuned), **ResNet-18 from scratch** (ablation), **MobileNetV2** (optional).

![lighting](outputs/figures/illumination_examples_scratches.png)

## Repository layout

```
steeldefect/          Python package: data, illumination, preprocessing, models, training, evaluation, plotting, inference
scripts/              01 prepare data, 02 example figures, 03 pilots, 04 train+evaluate, 05 aggregate results, 06 diagrams, 07 app samples
app/streamlit_app.py  Web frontend (classify an image, robustness check, results)
notebooks/            kaggle_run_all.ipynb: runs everything on Kaggle or Colab
tests/                pytest unit tests (run without the dataset)
docs/                 Phase 2 proposal (.docx), figures, submission checklist
data/                 Dataset instructions and the saved split (the images are not stored here)
outputs/              Results of the full run (figures, tables, reports, models)
outputs_reduced_cpu/  Results of a small CPU verification run (see below)
```

## Quick start

```bash
git clone https://github.com/YOUR-USERNAME/steel-surface-defect-illumination.git
cd steel-surface-defect-illumination
pip install -r requirements.txt

# 1. Get NEU-CLS (see data/README.md) and put the images in data/NEU-CLS/
python scripts/01_prepare_data.py --data-dir data/NEU-CLS      # checks, duplicate removal, split, dataset figures
python scripts/02_make_example_figures.py                       # lighting, preprocessing, augmentation examples

# 2. Optional: choose CLAHE / Retinex settings on the validation set
python scripts/03_pilots.py

# 3. Train and evaluate (main protocol: custom CNN and ResNet-18, 3 pipelines, 3 seeds)
python scripts/04_train_evaluate.py --models custom_cnn resnet18 --pipelines P0 P1 P2 --seeds 0 1 2
python scripts/04_train_evaluate.py --models resnet18_scratch --pipelines P0 --seeds 0 1 2

# 4. Tables, confusion matrices, classification reports, bar charts, heat maps
python scripts/05_aggregate_results.py

# 5. Frontend
streamlit run app/streamlit_app.py

# Tests (no dataset needed)
pytest -q
```

A GPU is recommended for the full protocol (about 30 to 45 minutes on a Kaggle T4). `python scripts/04_train_evaluate.py --quick`
runs a tiny test on CPU. Finished runs are saved in `outputs/runs/` and skipped when you run the command again.
ResNet-18 downloads its ImageNet weights on first use, so it needs internet access.

### Run on Kaggle (recommended)

1. Upload `notebooks/kaggle_run_all.ipynb` to Kaggle (File > Import Notebook), set **Accelerator: GPU** and **Internet: On**.
2. Add the input dataset **NEU surface defect database**.
3. Replace `YOUR-USERNAME` in the first code cell and press **Run All**.
4. Download `outputs_for_github.zip` from the Output tab and copy its content into `outputs/`.

More detail, including GitHub and Zenodo steps, is in `docs/SUBMISSION_CHECKLIST.md`.

## What the scripts write

| Output | Location |
|---|---|
| Accuracy and loss curves per run | `outputs/figures/curves/` |
| Confusion matrices (per model, pipeline, condition) and overview grids | `outputs/figures/confusion/`, `outputs/figures/confusion_grid_*.png` |
| Classification reports (precision, recall, F1, support) | `outputs/reports/classification_report_*.txt` |
| Macro F1 and accuracy by condition (mean and SD over seeds) | `outputs/figures/macro_f1_by_condition_*.png`, `outputs/tables/summary_*.csv` |
| Drop from clean, per-class metrics, model comparison | `outputs/tables/`, `outputs/figures/f1_drop_heatmap_*.png`, `per_class/`, `model_comparison_*.png` |
| Per-run predictions, history and metrics | `outputs/runs/<run>/` |
| Saved models (custom CNN and small checkpoints) | `outputs/models/` |

## Results of the reduced CPU run (preliminary)

These numbers come from a **small verification run on a CPU** (128 px images, at most 20 epochs, custom CNN with three seeds,
ResNet-18 from random weights with one seed; see `outputs_reduced_cpu/README.md`). They show that the pipeline works and give a first
impression. They are **not** the final study result: the ImageNet ResNet-18 comparison (RQ4) comes from the Kaggle notebook.
Macro F1-score on the test set, mean ± SD over seeds:

| Model, preprocessing | Seeds | clean | gradient mild | gradient strong | shadow mild | shadow strong | glare mild | glare strong |
|---|---|---|---|---|---|---|---|---|
| Custom CNN, P0 none | 3 | 0.959 ± 0.021 | 0.942 ± 0.021 | 0.852 ± 0.036 | 0.930 ± 0.011 | 0.696 ± 0.048 | 0.948 ± 0.031 | 0.802 ± 0.124 |
| Custom CNN, P1 CLAHE | 3 | 0.983 ± 0.002 | 0.973 ± 0.002 | 0.943 ± 0.017 | 0.970 ± 0.007 | 0.817 ± 0.060 | 0.983 ± 0.011 | 0.937 ± 0.036 |
| Custom CNN, P2 Retinex | 3 | 0.985 ± 0.000 | 0.990 ± 0.006 | 0.969 ± 0.012 | 0.982 ± 0.016 | 0.762 ± 0.063 | 0.977 ± 0.002 | 0.769 ± 0.056 |
| ResNet-18 random init, P0 none | 1 | 0.913 | 0.900 | 0.770 | 0.907 | 0.389 | 0.793 | 0.407 |

What this run suggests (to be confirmed by the full protocol):

* Lighting lowers macro F1-score for the unprocessed custom CNN, a little for mild changes and much more for strong shadow and strong glare (RQ1).
* CLAHE (P1) scored higher than no preprocessing under all three strong conditions (gradient, shadow, glare), and slightly higher on clean images.
  With three seeds the spread under strong shadow is large, so treat the size of that gain with care (RQ2).
* Retinex (P2) gave the best score under gradients, but under strong shadow it was only slightly above no preprocessing (within the spread)
  and under strong glare it was not better than no preprocessing. The Retinex settings came from a short single-seed pilot, so this may change.
* A ResNet-18 trained from random weights on 1,259 images was clearly less robust than the small custom CNN (one seed). Whether ImageNet weights change this is the open RQ4 question.
* Per-class results and confusion matrices are in `outputs_reduced_cpu/tables/per_class_metrics.csv` and `outputs_reduced_cpu/figures/`.

![macro F1 by condition](outputs_reduced_cpu/figures/macro_f1_by_condition_custom_cnn.png)


## Limitations

* Lighting is simulated, not recorded in a real steel mill.
* One dataset and one fixed split: seeds show training variation, not split variation. Each test class has only 45 images, so per-class results are noisy.
* The original NEU-CLS images may already contain some lighting variation, so "clean" is not perfectly even lighting.
* CLAHE and Retinex settings come from short single-seed pilots; strong glare saturates pixels, which no preprocessing can undo.
* The web app is a demonstration, not a validated inspection system.

## Data, licence and citation

* Dataset: K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects", *Applied Surface Science*, 285, 858-864, 2013. The dataset belongs to its providers; see `data/README.md`. It is not redistributed here, except a few example images (`app/samples/`, figures).
* Code: MIT licence (`LICENSE`). Cite this repository with `CITATION.cff` or the Zenodo DOI above.
