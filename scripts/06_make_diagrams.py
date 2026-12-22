"""Step 6: two diagrams for the proposal and README: experiment workflow and the custom CNN.

    python scripts/06_make_diagrams.py
"""
import _common  # noqa: F401

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from steeldefect import config as C

OUT = C.ROOT / "docs" / "figures"
BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"


def box(ax, x, y, w, h, text, fc, tc="white", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=GREY, lw=1.4))


def workflow():
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.7); ax.axis("off")
    w, h, gap = 2.7, 1.45, 0.4
    xs = [0.0 + i * (w + gap) for i in range(4)]
    y1, y2 = 3.05, 0.2
    row1 = [
        ("NEU-CLS\n1,799 images\n(duplicate removed)", BLUE),
        ("Stratified split\n70 / 15 / 15\non original images", BLUE),
        ("Add lighting to\nval and test copies\n(6 versions each)", BLUE),
        ("Preprocessing\nP0 none, P1 CLAHE\nP2 Retinex, resize", ORANGE),
    ]
    row2 = [
        ("Two models\nCustom CNN\nResNet-18", AQUA),
        ("Train on clean\nimages, early stop\n3 seeds", GREY),
        ("Test on 7 lighting\nconditions (clean +\n3 types x 2 levels)", GREY),
        ("Accuracy, precision,\nrecall, F1, confusion\nmatrix, reports", INK),
    ]
    for x, (t, c) in zip(xs, row1):
        box(ax, x, y1, w, h, t, c, fs=9.5)
    for x, (t, c) in zip(xs, row2):
        box(ax, x, y2, w, h, t, c, fs=9.5, bold=(c == AQUA))
    for i in range(3):
        arrow(ax, xs[i] + w + 0.03, y1 + h / 2, xs[i + 1] - 0.03, y1 + h / 2)
        arrow(ax, xs[i] + w + 0.03, y2 + h / 2, xs[i + 1] - 0.03, y2 + h / 2)
    # connector from last box of row 1 down and back to first box of row 2
    xm = xs[3] + w / 2
    ymid = (y1 + y2 + h) / 2
    ax.plot([xm, xm], [y1 - 0.03, ymid], color=GREY, lw=1.4)
    ax.plot([xm, xs[0] + w / 2], [ymid, ymid], color=GREY, lw=1.4)
    arrow(ax, xs[0] + w / 2, ymid, xs[0] + w / 2, y2 + h + 0.03)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "workflow.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.7); ax.axis("off")
    w, h, gap = 2.7, 1.45, 0.4
    xs = [0.0 + i * (w + gap) for i in range(4)]
    y1, y2 = 3.05, 0.2
    row1 = [
        ("Input\n1 x 224 x 224\n(normalised)", GREY),
        ("Block 1\nConv 3x3, 32\nBN, ReLU, MaxPool\n32 x 112 x 112", BLUE),
        ("Block 2\nConv 3x3, 64\nBN, ReLU, MaxPool\n64 x 56 x 56", BLUE),
        ("Block 3\nConv 3x3, 128\nBN, ReLU, MaxPool\n128 x 28 x 28", BLUE),
    ]
    row2 = [
        ("Block 4\nConv 3x3, 256\nBN, ReLU, MaxPool\n256 x 14 x 14", BLUE),
        ("Global average\npooling\n256", ORANGE),
        ("Dropout 0.4\nLinear 256 to 6", AQUA),
        ("6 class scores\n(softmax inside\nthe loss)", INK),
    ]
    for x, (t, c) in zip(xs, row1):
        box(ax, x, y1, w, h, t, c, fs=9.5)
    for x, (t, c) in zip(xs, row2):
        box(ax, x, y2, w, h, t, c, fs=9.5)
    for i in range(3):
        arrow(ax, xs[i] + w + 0.03, y1 + h / 2, xs[i + 1] - 0.03, y1 + h / 2)
        arrow(ax, xs[i] + w + 0.03, y2 + h / 2, xs[i + 1] - 0.03, y2 + h / 2)
    xm = xs[3] + w / 2
    ymid = (y1 + y2 + h) / 2
    ax.plot([xm, xm], [y1 - 0.03, ymid], color=GREY, lw=1.4)
    ax.plot([xm, xs[0] + w / 2], [ymid, ymid], color=GREY, lw=1.4)
    arrow(ax, xs[0] + w / 2, ymid, xs[0] + w / 2, y2 + h + 0.03)
    fig.savefig(OUT / "custom_cnn_architecture.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    workflow()
    architecture()
    print("Saved diagrams to", OUT)
