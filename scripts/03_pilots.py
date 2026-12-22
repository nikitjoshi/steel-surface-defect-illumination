"""Step 3 (optional but recommended): choose settings using the VALIDATION set only.

(a) Preprocessing settings. For every candidate CLAHE / Retinex setting a short pilot
    model is trained on clean training images and scored on the validation images
    (clean + 6 lighting versions). The setting with the best mean validation macro F1
    is written to outputs/pilots/chosen_params.json and used by step 4 automatically.

(b) ResNet-18 fine-tuning strategy (needs ImageNet weights, i.e. Internet access).
    Compares training all layers, only the last stage + new layer, or only the new layer.

The test set is never touched here.

    python scripts/03_pilots.py --pilot-model custom_cnn --epochs 8 --img-size 96
    python scripts/03_pilots.py --finetune-pilot --epochs 8
"""
import _common  # noqa: F401

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from steeldefect import config as C
from steeldefect import data as D
from steeldefect.evaluation import compute_metrics
from steeldefect.experiment import subset
from steeldefect.preprocessing import prepare_images
from steeldefect.training import TrainConfig, get_device, predict_probs, to_tensor, train_model


def fit_and_score(cfg, df, images, pipe_params, quiet=True):
    tr, y_tr, tr_i = subset(df, images, "train")
    va, y_va, va_i = subset(df, images, "val")
    x_tr = to_tensor(prepare_images(tr, cfg.pipeline, cfg.img_size, pipe_params, "clean", tr_i))
    x_va = to_tensor(prepare_images(va, cfg.pipeline, cfg.img_size, pipe_params, "clean", va_i))
    model, hist, info = train_model(cfg, x_tr, y_tr, x_va, y_va, log=(lambda *_: None) if quiet else print)
    scores = {}
    for cond in C.CONDITIONS:
        x = to_tensor(prepare_images(va, cfg.pipeline, cfg.img_size, pipe_params, cond, va_i))
        pred = predict_probs(model, x, get_device()).argmax(1)
        scores[cond] = compute_metrics(y_va, pred)["macro_f1"]
    return scores, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default=str(C.OUTPUT_DIR))
    ap.add_argument("--pilot-model", default="custom_cnn", choices=C.MODELS)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--img-size", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--finetune-pilot", action="store_true", help="run part (b) instead of part (a)")
    args = ap.parse_args()

    out = Path(args.out_dir) / "pilots"
    out.mkdir(parents=True, exist_ok=True)
    df = D.load_split(args.data_dir)
    images = D.load_images(df)

    if args.finetune_pilot:
        rows = []
        for strat in ("all", "layer4", "head"):
            cfg = TrainConfig(model="resnet18", pipeline="P0", seed=args.seed, epochs=args.epochs,
                              img_size=args.img_size, finetune=strat)
            scores, info = fit_and_score(cfg, df, images, {})
            rows.append({"finetune": strat, "val_macro_f1_clean": scores["clean"],
                         "val_macro_f1_mean_all": float(np.mean(list(scores.values()))),
                         "trainable_params": info["parameters"]["trainable"]})
            print(rows[-1])
        res = pd.DataFrame(rows).sort_values("val_macro_f1_clean", ascending=False)
        res.to_csv(out / "finetune_grid.csv", index=False)
        (out / "finetune_choice.json").write_text(json.dumps({"finetune": res.iloc[0]["finetune"]}))
        print("Chosen strategy:", res.iloc[0]["finetune"])
        return

    rows = []
    base_cfg = dict(model=args.pilot_model, seed=args.seed, epochs=args.epochs, img_size=args.img_size)
    scores, _ = fit_and_score(TrainConfig(pipeline="P0", **base_cfg), df, images, {})
    rows.append({"pipeline": "P0", "params": "{}", **{f"val_f1_{k}": v for k, v in scores.items()},
                 "val_f1_mean": float(np.mean(list(scores.values())))})
    print("P0 baseline: mean val macro F1 =", round(rows[-1]["val_f1_mean"], 4))

    chosen = {}
    for pipe, grid in C.PILOT_GRID.items():
        best = None
        for params in grid:
            scores, _ = fit_and_score(TrainConfig(pipeline=pipe, **base_cfg), df, images, params)
            row = {"pipeline": pipe, "params": json.dumps(params), **{f"val_f1_{k}": v for k, v in scores.items()},
                   "val_f1_mean": float(np.mean(list(scores.values())))}
            rows.append(row)
            print(f"{pipe} {params}: mean val macro F1 = {row['val_f1_mean']:.4f}")
            if best is None or row["val_f1_mean"] > best[0]:
                best = (row["val_f1_mean"], params)
        chosen[pipe] = best[1]

    pd.DataFrame(rows).to_csv(out / "preprocessing_grid.csv", index=False)
    (out / "chosen_params.json").write_text(json.dumps(chosen, indent=2))
    print("Chosen settings (validation only):", chosen)


if __name__ == "__main__":
    main()
