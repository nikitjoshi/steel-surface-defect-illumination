"""Figures: dataset overview, lighting examples, training curves, confusion matrices,
result bar charts and heatmaps. Every function saves a PNG and returns its path."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from . import config as C

# Categorical slots 1-3 of the validated palette (blue, orange, aqua), in fixed order.
PIPE_COLORS = {"P0": "#257de0", "P1": "#f47230", "P2": "#00b894"}
MODEL_COLORS = {"custom_cnn": "#257de0", "resnet18": "#f47230", "resnet18_scratch": "#00b894",
                "mobilenet_v2": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#a9cbf2", "#257de0", "#0b3a73"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.edgecolor": "#999999",
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 11, "legend.frameon": False,
})


def _short(name: str) -> str:
    return name.replace("_", " ")


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Dataset figures
# --------------------------------------------------------------------------- #
def plot_class_distribution(df: pd.DataFrame, path) -> Path:
    counts = df.groupby(["label", "split"]).size().unstack(fill_value=0).reindex(C.CLASS_NAMES)
    counts = counts[["train", "val", "test"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = np.zeros(len(counts))
    colors = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
    for split in counts.columns:
        ax.bar([_short(c) for c in counts.index], counts[split], bottom=bottom, label=split,
               color=colors[split], edgecolor="white", linewidth=1.5, width=0.7)
        for i, v in enumerate(counts[split]):
            ax.text(i, bottom[i] + v / 2, str(v), ha="center", va="center", color="white", fontsize=9)
        bottom += counts[split].values
    ax.set_ylabel("Number of images")
    ax.set_title("NEU-CLS class distribution and 70/15/15 split (300 images per class)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    return _save(fig, path)


def plot_sample_grid(images: np.ndarray, df: pd.DataFrame, path, per_class: int = 5, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(C.CLASS_NAMES), per_class, figsize=(per_class * 1.45, len(C.CLASS_NAMES) * 1.45))
    for r, cls in enumerate(C.CLASS_NAMES):
        idx = np.where((df["label"] == cls).values)[0]
        pick = rng.choice(idx, per_class, replace=False)
        for c, i in enumerate(pick):
            axes[r, c].imshow(images[i], cmap="gray", vmin=0, vmax=255)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            for s in axes[r, c].spines.values():
                s.set_visible(False)
        axes[r, 0].set_ylabel(_short(cls), rotation=0, ha="right", va="center", fontsize=12)
    fig.suptitle("NEU-CLS: example images per defect class", fontsize=13, y=1.0)
    return _save(fig, path)


def plot_illumination_examples(img: np.ndarray, index: int, path) -> Path:
    from .illumination import apply_condition

    fig, axes = plt.subplots(2, 4, figsize=(9, 5.6))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, cond in zip(axes.ravel(), C.CONDITIONS):
        ax.imshow(apply_condition(img, cond, index), cmap="gray", vmin=0, vmax=255)
        ax.set_title(_short(cond), fontsize=12)
    fig.suptitle("Simulated uneven illumination applied to one NEU-CLS test image", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.0)
    return _save(fig, path)


def plot_preprocessing_examples(img: np.ndarray, index: int, params: dict, path,
                                conditions=("clean", "gradient_strong", "shadow_strong", "glare_strong")) -> Path:
    from .illumination import apply_condition
    from .preprocessing import apply_pipeline

    fig, axes = plt.subplots(len(C.PIPELINES), len(conditions), figsize=(len(conditions) * 2.4, len(C.PIPELINES) * 2.5))
    fs_title, fs_row = 13, 12
    for r, pipe in enumerate(C.PIPELINES):
        for c, cond in enumerate(conditions):
            lit = apply_condition(img, cond, index)
            out = apply_pipeline(lit, pipe, params.get(pipe))
            axes[r, c].imshow(out, cmap="gray", vmin=0, vmax=255)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            for s in axes[r, c].spines.values():
                s.set_visible(False)
            if r == 0:
                axes[r, c].set_title(_short(cond), fontsize=fs_title)
        axes[r, 0].set_ylabel(C.PIPELINE_LABELS[pipe].replace(": ", ":\n"), rotation=0, ha="right", va="center", fontsize=fs_row)
    fig.suptitle("Preprocessing (rows) applied to the same image under different lighting (columns)", fontsize=13, y=1.0)
    return _save(fig, path)


def plot_augmentation_examples(batch_before: np.ndarray, batch_after: np.ndarray, path) -> Path:
    n = len(batch_before)
    fig, axes = plt.subplots(2, n, figsize=(n * 2, 4.4))
    for i in range(n):
        axes[0, i].imshow(batch_before[i], cmap="gray", vmin=0, vmax=1)
        axes[1, i].imshow(batch_after[i], cmap="gray", vmin=0, vmax=1)
        for r in (0, 1):
            axes[r, i].axis("off")
    axes[0, 0].set_title("original", fontsize=9, loc="left")
    axes[1, 0].set_title("after random flip + rotation (max 10 deg)", fontsize=9, loc="left")
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# Training figures
# --------------------------------------------------------------------------- #
def plot_training_curves(history: pd.DataFrame, title: str, path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ep = history["epoch"]
    axes[0].plot(ep, history["train_acc"], color="#257de0", lw=2, label="train")
    axes[0].plot(ep, history["val_acc"], color="#f47230", lw=2, label="validation")
    axes[0].set_title("Accuracy"); axes[0].set_xlabel("Epoch"); axes[0].set_ylim(0, 1.02)
    axes[1].plot(ep, history["train_loss"], color="#257de0", lw=2, label="train")
    axes[1].plot(ep, history["val_loss"], color="#f47230", lw=2, label="validation")
    axes[1].set_title("Loss"); axes[1].set_xlabel("Epoch")
    for ax in axes:
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        ax.legend()
    fig.suptitle(title, y=1.04)
    return _save(fig, path)


def plot_confusion_matrix(cm, title: str, path, normalise: bool = False, ax=None, small: bool = False):
    cm = np.asarray(cm, dtype=float)
    shown = cm / cm.sum(1, keepdims=True).clip(min=1) if normalise else cm
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(shown, cmap=SEQ, vmin=0, vmax=shown.max() if shown.max() > 0 else 1)
    labels = [_short(c) for c in C.CLASS_NAMES]
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels if not small else [l[:4] for l in labels], rotation=35 if not small else 0,
                       ha="right" if not small else "center", fontsize=9 if not small else 6)
    ax.set_yticklabels(labels if not small else [l[:4] for l in labels], fontsize=9 if not small else 6)
    ax.spines[:].set_visible(False)
    thresh = shown.max() / 2 if shown.max() > 0 else 0.5
    if not small:
        for i in range(len(labels)):
            for j in range(len(labels)):
                v = shown[i, j]
                txt = f"{v:.2f}" if normalise else f"{int(v)}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                        color="white" if v > thresh else INK)
        ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(title, fontsize=10 if not small else 8)
    if own:
        return _save(fig, path)
    return ax


def plot_confusion_grid(cms: dict, title: str, path) -> Path:
    """cms: {(pipeline, condition): 6x6 matrix}; rows = pipelines, columns = conditions."""
    pipes = [p for p in C.PIPELINES if any(k[0] == p for k in cms)]
    fig, axes = plt.subplots(len(pipes), len(C.CONDITIONS), figsize=(len(C.CONDITIONS) * 2.1, len(pipes) * 2.3),
                             squeeze=False)
    for r, p in enumerate(pipes):
        for c, cond in enumerate(C.CONDITIONS):
            ax = axes[r, c]
            if (p, cond) in cms:
                plot_confusion_matrix(cms[(p, cond)], _short(cond) if r == 0 else "", None, ax=ax, small=True)
            else:
                ax.axis("off")
        axes[r, 0].set_ylabel(p, rotation=0, ha="right", va="center", fontsize=10, fontweight="bold")
    fig.suptitle(title, y=1.0)
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# Result figures
# --------------------------------------------------------------------------- #
def plot_metric_by_condition(summary: pd.DataFrame, model: str, metric: str, path) -> Path:
    """Grouped bars: conditions on the x axis, one bar per pipeline, error bars = SD over seeds."""
    d = summary[summary["model"] == model]
    pipes = [p for p in C.PIPELINES if p in d["pipeline"].unique()]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = 0.8 / max(len(pipes), 1)
    x = np.arange(len(C.CONDITIONS))
    for k, p in enumerate(pipes):
        dd = d[d["pipeline"] == p].set_index("condition").reindex(C.CONDITIONS)
        ax.bar(x + (k - (len(pipes) - 1) / 2) * width, dd[f"{metric}_mean"], width * 0.92,
               yerr=dd[f"{metric}_std"], capsize=2, color=PIPE_COLORS[p], label=C.PIPELINE_LABELS[p],
               error_kw={"elinewidth": 1, "ecolor": "#444444"})
    ax.set_xticks(x); ax.set_xticklabels([_short(c) for c in C.CONDITIONS], rotation=20, ha="right")
    nice = {"macro_f1": "Macro F1-score", "accuracy": "Accuracy"}[metric]
    ax.set_ylabel(nice); ax.set_ylim(0, 1.05)
    ax.set_title(f"{C.MODEL_LABELS.get(model, model)}: {nice} on the test set by lighting condition (mean ± SD over seeds)")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(ncol=len(pipes), loc="upper center", bbox_to_anchor=(0.5, -0.28))
    return _save(fig, path)


def plot_model_comparison(summary: pd.DataFrame, pipeline: str, metric: str, path) -> Path:
    d = summary[summary["pipeline"] == pipeline]
    models = [m for m in C.MODELS if m in d["model"].unique()]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = 0.8 / max(len(models), 1)
    x = np.arange(len(C.CONDITIONS))
    for k, m in enumerate(models):
        dd = d[d["model"] == m].set_index("condition").reindex(C.CONDITIONS)
        ax.bar(x + (k - (len(models) - 1) / 2) * width, dd[f"{metric}_mean"], width * 0.92,
               yerr=dd[f"{metric}_std"], capsize=2, color=MODEL_COLORS[m], label=C.MODEL_LABELS[m],
               error_kw={"elinewidth": 1, "ecolor": "#444444"})
    ax.set_xticks(x); ax.set_xticklabels([_short(c) for c in C.CONDITIONS], rotation=20, ha="right")
    nice = {"macro_f1": "Macro F1-score", "accuracy": "Accuracy"}[metric]
    ax.set_ylabel(nice); ax.set_ylim(0, 1.05)
    ax.set_title(f"Model comparison under {C.PIPELINE_LABELS[pipeline]}: {nice} by lighting condition")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, -0.28))
    return _save(fig, path)


def plot_heatmap(table: pd.DataFrame, title: str, path, fmt: str = "{:.2f}", vmin=None, vmax=None,
                 xlabel: str = "", ylabel: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(1.0 + 1.05 * table.shape[1], 0.9 + 0.5 * table.shape[0]))
    vals = table.values.astype(float)
    ax.imshow(vals, cmap=SEQ, vmin=np.nanmin(vals) if vmin is None else vmin,
              vmax=np.nanmax(vals) if vmax is None else vmax, aspect="auto")
    ax.set_xticks(range(table.shape[1])); ax.set_xticklabels([_short(str(c)) for c in table.columns], rotation=30, ha="right")
    ax.set_yticks(range(table.shape[0])); ax.set_yticklabels([_short(str(i)) for i in table.index])
    lo, hi = (np.nanmin(vals) if vmin is None else vmin), (np.nanmax(vals) if vmax is None else vmax)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            dark = (v - lo) / (hi - lo + 1e-9) > 0.55
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.5, color="white" if dark else INK)
    ax.spines[:].set_visible(False)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    return _save(fig, path)
