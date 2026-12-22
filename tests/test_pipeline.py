"""Unit tests that run in seconds and need no dataset (synthetic images only).

    pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from steeldefect import config as C
from steeldefect import data as D
from steeldefect.evaluation import compute_metrics
from steeldefect.illumination import apply_condition
from steeldefect.models import CustomCNN, build_model
from steeldefect.preprocessing import apply_pipeline, prepare_images
from steeldefect.training import TrainConfig, augment_batch, train_model, to_tensor


@pytest.fixture(scope="module")
def img():
    rng = np.random.default_rng(0)
    base = 90 + 30 * rng.random((200, 200))
    base[80:90, :] += 60  # a bright line, like a scratch
    return np.clip(base, 0, 255).astype(np.uint8)


# ---- data and split ------------------------------------------------------------------
def fake_table(n_per_class=20):
    rows = []
    for ci, c in enumerate(C.CLASS_NAMES):
        for k in range(1, n_per_class + 1):
            rows.append({"image_id": f"{c}_{k:04d}", "label": c, "label_idx": ci})
    return pd.DataFrame(rows)


def test_label_parsing():
    assert D.label_from_path(Path("Cr_12.bmp")) == ("crazing", 12)
    assert D.label_from_path(Path("PS_214.bmp"))[0] == "pitted_surface"
    assert D.label_from_path(Path("rolled-in_scale_7.jpg"))[0] == "rolled-in_scale"
    assert D.label_from_path(Path("x/scratches/img_3.png"))[0] == "scratches"
    assert D.label_from_path(Path("Thumbs.db"))[0] is None


def test_split_is_stratified_disjoint_and_reproducible():
    df = fake_table(100)
    a, b = D.make_split(df), D.make_split(df)
    D.check_no_overlap(a)
    assert a["split"].tolist() == b["split"].tolist()
    assert a.split.value_counts().to_dict() == {"train": 420, "val": 90, "test": 90}
    assert (a.groupby(["split", "label"]).size().unstack().loc["test"] == 15).all()


# ---- illumination --------------------------------------------------------------------
@pytest.mark.parametrize("cond", C.CONDITIONS)
def test_illumination_is_deterministic_and_valid(img, cond):
    a, b = apply_condition(img, cond, 5), apply_condition(img, cond, 5)
    assert a.dtype == np.uint8 and a.shape == img.shape
    assert np.array_equal(a, b)


def test_conditions_change_brightness_as_expected(img):
    assert np.array_equal(apply_condition(img, "clean", 0), img)
    assert apply_condition(img, "gradient_strong", 0).mean() < img.mean()
    assert apply_condition(img, "shadow_strong", 0).mean() < img.mean()
    g = apply_condition(img, "glare_strong", 0)
    assert g.mean() > img.mean() and (g == 255).sum() > 0  # saturated pixels
    # strong is stronger than mild
    assert apply_condition(img, "gradient_strong", 3).mean() < apply_condition(img, "gradient_mild", 3).mean()


def test_different_images_get_different_lighting(img):
    assert not np.array_equal(apply_condition(img, "glare_mild", 1), apply_condition(img, "glare_mild", 2))


# ---- preprocessing -------------------------------------------------------------------
@pytest.mark.parametrize("pipe", C.PIPELINES)
def test_preprocessing_shape_and_dtype(img, pipe):
    out = apply_pipeline(img, pipe)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_retinex_reduces_gradient_effect(img):
    """Retinex output should depend less on a smooth brightness gradient than the raw image does."""
    lit = apply_condition(img, "gradient_strong", 0)
    raw_diff = np.abs(lit.astype(float) - img).mean()
    msr_diff = np.abs(apply_pipeline(lit, "P2").astype(float) - apply_pipeline(img, "P2").astype(float)).mean()
    assert msr_diff < raw_diff


def test_prepare_images_resizes(img):
    out = prepare_images(np.stack([img, img]), "P1", 64, condition="shadow_mild")
    assert out.shape == (2, 64, 64) and out.dtype == np.uint8


# ---- models and training -------------------------------------------------------------
def test_custom_cnn_output_shape():
    m = CustomCNN()
    assert m(torch.rand(3, 1, 96, 96)).shape == (3, 6)


def test_resnet_scratch_output_shape():
    m = build_model("resnet18_scratch")
    assert m(torch.rand(2, 1, 64, 64)).shape == (2, 6)


def test_finetune_strategies_freeze_layers():
    import torchvision
    from steeldefect.models import _apply_finetune_strategy

    b = torchvision.models.resnet18(weights=None)
    b.fc = torch.nn.Linear(512, 6)
    _apply_finetune_strategy(b, "head")
    assert {n.split(".")[0] for n, p in b.named_parameters() if p.requires_grad} == {"fc"}
    b2 = torchvision.models.resnet18(weights=None)
    b2.fc = torch.nn.Linear(512, 6)
    _apply_finetune_strategy(b2, "layer4")
    assert {n.split(".")[0] for n, p in b2.named_parameters() if p.requires_grad} == {"layer4", "fc"}


def test_augmentation_keeps_shape_and_range():
    x = torch.rand(4, 1, 64, 64)
    y = augment_batch(x, torch.Generator().manual_seed(0))
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1


def test_training_runs_and_learns_on_toy_data():
    rng = np.random.default_rng(0)
    n = 60
    y = np.repeat(np.arange(6), n // 6)
    x = rng.integers(0, 40, (n, 32, 32)).astype(np.uint8)
    for i, c in enumerate(y):  # class k = bright band at row 4k
        x[i, 4 * c : 4 * c + 4, :] = 220
    xt = to_tensor(x)
    cfg = TrainConfig(model="custom_cnn", epochs=15, batch_size=12, img_size=32, patience=15, augment=False)
    _, hist, info = train_model(cfg, xt, y, xt, y, log=lambda *_: None)
    assert hist["train_loss"].iloc[-1] < hist["train_loss"].iloc[0]
    assert info["best_epoch"] >= 1


def test_metrics_perfect_and_wrong():
    y = np.repeat(np.arange(6), 5)
    assert compute_metrics(y, y)["macro_f1"] == 1.0
    assert compute_metrics(y, (y + 1) % 6)["accuracy"] == 0.0
