"""Step 4: train and evaluate every (model, pipeline, seed) combination.

Main protocol from the proposal (Experiments A, B, C, E):

    python scripts/04_train_evaluate.py --models custom_cnn resnet18 --pipelines P0 P1 P2 --seeds 0 1 2

Each finished run is saved in outputs/runs/<run name>/ and skipped on re-run, so you can
stop and continue (useful on Kaggle/Colab). Use --force to repeat runs.

Quick test (a few minutes on CPU):

    python scripts/04_train_evaluate.py --quick
"""
import _common  # noqa: F401

import argparse
import time
from pathlib import Path

import torch

from steeldefect import config as C
from steeldefect import data as D
from steeldefect.experiment import load_preprocess_params, run_one
from steeldefect.training import TrainConfig, get_device


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default=str(C.OUTPUT_DIR))
    ap.add_argument("--models", nargs="+", default=["custom_cnn", "resnet18"], choices=C.MODELS)
    ap.add_argument("--pipelines", nargs="+", default=C.PIPELINES, choices=C.PIPELINES)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--img-size", type=int, default=C.IMG_SIZE)
    ap.add_argument("--patience", type=int, default=C.PATIENCE)
    ap.add_argument("--lr", type=float, default=None, help="override the default learning rate")
    ap.add_argument("--finetune", default=None, choices=["all", "head", "layer4"],
                    help="ResNet-18 layers to train (default: the pilot's choice, else all)")
    ap.add_argument("--train-illumination", action="store_true",
                    help="optional Experiment D: random lighting on copies of training images")
    ap.add_argument("--no-save-models", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run even if results exist")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test: 1 seed, 2 epochs, 96 px")
    args = ap.parse_args()

    if args.quick:
        args.seeds, args.epochs, args.img_size = args.seeds[:1], 2, 96

    out = Path(args.out_dir)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    print(f"Device: {get_device()}  |  threads: {torch.get_num_threads()}")

    df = D.load_split(args.data_dir)
    images = D.load_images(df)
    params = load_preprocess_params(out)
    print("Preprocessing settings:", params)

    finetune = args.finetune
    if finetune is None:
        choice = out / "pilots" / "finetune_choice.json"
        finetune = __import__("json").loads(choice.read_text())["finetune"] if choice.exists() else "all"
    print("ResNet fine-tuning strategy:", finetune)

    combos = [(m, p, s) for m in args.models for p in args.pipelines for s in args.seeds]
    t0 = time.time()
    for k, (model, pipe, seed) in enumerate(combos, 1):
        name = f"{model}_{pipe}_seed{seed}" + ("_trainlight" if args.train_illumination else "")
        if (out / "runs" / name / "metrics.json").exists() and not args.force:
            print(f"[{k}/{len(combos)}] {name}: already done, skipping")
            continue
        print(f"[{k}/{len(combos)}] starting {name}")
        cfg = TrainConfig(model=model, pipeline=pipe, seed=seed, epochs=args.epochs, batch_size=args.batch_size,
                          img_size=args.img_size, patience=args.patience, lr=args.lr, finetune=finetune,
                          train_illumination=args.train_illumination)
        run_one(cfg, df, images, params, out, save_model=not args.no_save_models)
    print(f"All runs finished in {(time.time() - t0) / 60:.1f} min. Next: python scripts/05_aggregate_results.py")


if __name__ == "__main__":
    main()
