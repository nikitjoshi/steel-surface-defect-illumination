# Reduced CPU verification run

This folder holds the output of a **small run made on a CPU-only machine** to check that the whole pipeline works
(data loading, lighting simulation, preprocessing, training, evaluation under 7 conditions, aggregation, figures, web app).
It is **not** the study result.

| | Reduced run (this folder) | Full protocol (`outputs/`, Kaggle notebook) |
|---|---|---|
| Image size | 128 px | 224 px |
| Epochs / early stopping | at most 20 / patience 5 | at most 30 / patience 7 |
| Models | custom CNN (P0, P1, P2) and ResNet-18 from random weights (P0) | custom CNN and ImageNet ResNet-18 (P0, P1, P2), plus ResNet-18 from random weights |
| Seeds | custom CNN: 0, 1, 2; ResNet-18 from random weights: 0 | 0, 1, 2 |
| ImageNet weights | not available on that machine | yes |
| Preprocessing settings | chosen in a short pilot (custom CNN, 8 epochs, 96 px, one seed, validation set only): CLAHE clip limit 2 with 4 x 4 tiles, Retinex scales 10, 30, 80 | re-chosen in the notebook with ResNet-18 |

Layout: `runs/` (per-run history, predictions, metrics), `models/` (small custom CNN checkpoints used by the web app),
`pilots/`, `tables/`, `reports/` (classification reports), `figures/` (curves, confusion matrices, bar charts, heat maps).

Do not copy these files into `outputs/`: the notebook skips runs that already exist, which would mix the two protocols.
