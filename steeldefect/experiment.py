"""One experiment run = one model + one preprocessing pipeline + one seed.

For each run: train on CLEAN training images, stop early on CLEAN validation loss,
then evaluate on the validation and test sets under all 7 lighting conditions.
The same preprocessing is applied to training, validation and test images.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as C
from .evaluation import compute_metrics, report_text
from .illumination import random_condition
from .plotting import plot_training_curves
from .preprocessing import apply_pipeline, prepare_images, resize
from .training import TrainConfig, predict_probs, save_checkpoint, to_tensor, train_model, get_device


def load_preprocess_params(out_dir: Path = C.OUTPUT_DIR) -> dict:
    """Defaults, replaced by the settings chosen on validation data if pilots were run."""
    params = {k: dict(v) for k, v in C.DEFAULT_PREPROCESS_PARAMS.items()}
    chosen = Path(out_dir) / "pilots" / "chosen_params.json"
    if chosen.exists():
        for k, v in json.loads(chosen.read_text()).items():
            if k in params:
                params[k] = v
    return params


def subset(df: pd.DataFrame, images: np.ndarray, split: str):
    mask = (df["split"] == split).values
    return images[mask], df.loc[mask, "label_idx"].values.astype(np.int64), np.where(mask)[0]


def run_one(
    cfg: TrainConfig,
    df: pd.DataFrame,
    images: np.ndarray,
    params: dict,
    out_dir: Path,
    save_model: bool = True,
    log=print,
) -> dict:
    run_name = f"{cfg.model}_{cfg.pipeline}_seed{cfg.seed}" + ("_trainlight" if cfg.train_illumination else "")
    run_dir = Path(out_dir) / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    pipe_params = params.get(cfg.pipeline, {})
    log(f"=== {run_name} ===")

    tr_imgs, y_tr, tr_idx = subset(df, images, "train")
    va_imgs, y_va, va_idx = subset(df, images, "val")
    te_imgs, y_te, te_idx = subset(df, images, "test")

    x_tr = to_tensor(prepare_images(tr_imgs, cfg.pipeline, cfg.img_size, pipe_params, "clean", tr_idx))
    x_va = to_tensor(prepare_images(va_imgs, cfg.pipeline, cfg.img_size, pipe_params, "clean", va_idx))

    epoch_fn = None
    if cfg.train_illumination:  # optional Experiment D: random lighting on COPIES of training images
        def epoch_fn(epoch: int):
            rng = np.random.default_rng([C.ILLUMINATION_SEED, cfg.seed, epoch])
            out = np.empty((len(tr_imgs), cfg.img_size, cfg.img_size), dtype=np.uint8)
            for i, im in enumerate(tr_imgs):
                lit = random_condition(im, int(tr_idx[i]), rng)
                out[i] = resize(apply_pipeline(lit, cfg.pipeline, pipe_params), cfg.img_size)
            return to_tensor(out)

    model, history, info = train_model(cfg, x_tr, y_tr, x_va, y_va, train_epoch_fn=epoch_fn, log=log)
    device = get_device()
    model.eval()

    metrics = {"val": {}, "test": {}}
    pred_rows = []
    reports = {}
    for split, imgs, y, idx in (("val", va_imgs, y_va, va_idx), ("test", te_imgs, y_te, te_idx)):
        for cond in C.CONDITIONS:
            x = to_tensor(prepare_images(imgs, cfg.pipeline, cfg.img_size, pipe_params, cond, idx))
            probs = predict_probs(model, x, device)
            pred = probs.argmax(1)
            metrics[split][cond] = compute_metrics(y, pred)
            if split == "test":
                reports[cond] = report_text(y, pred)
                pred_rows.append(pd.DataFrame({
                    "image_id": df["image_id"].values[idx], "condition": cond, "y_true": y, "y_pred": pred,
                    "confidence": probs.max(1),
                }))
        log(
            f"  {split}: " + ", ".join(f"{c}={metrics[split][c]['macro_f1']:.3f}" for c in C.CONDITIONS)
        )

    history.to_csv(run_dir / "history.csv", index=False)
    pd.concat(pred_rows).to_csv(run_dir / "test_predictions.csv", index=False)
    (run_dir / "classification_reports.json").write_text(json.dumps(reports, indent=2))
    result = {
        "run": run_name,
        "model": cfg.model,
        "pipeline": cfg.pipeline,
        "seed": cfg.seed,
        "train_illumination": cfg.train_illumination,
        "img_size": cfg.img_size,
        "pipeline_params": pipe_params,
        "info": info,
        "metrics": metrics,
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2))

    plot_training_curves(
        history, f"{C.MODEL_LABELS[cfg.model]} | {C.PIPELINE_LABELS[cfg.pipeline]} | seed {cfg.seed}",
        Path(out_dir) / "figures" / "curves" / f"curves_{run_name}.png",
    )
    if save_model:
        ck = Path(out_dir) / "models"
        ck.mkdir(parents=True, exist_ok=True)
        save_checkpoint(ck / f"{run_name}.pt", model, {
            "model": cfg.model, "pipeline": cfg.pipeline, "pipeline_params": pipe_params,
            "seed": cfg.seed, "img_size": cfg.img_size, "class_names": C.CLASS_NAMES,
            "best_epoch": info["best_epoch"], "test_macro_f1_clean": metrics["test"]["clean"]["macro_f1"],
        })
    return result
