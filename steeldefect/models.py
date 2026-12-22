"""Models: a compact custom CNN and transfer-learning models.

All models take a single-channel image in [0, 1] with shape (B, 1, H, W) and
return class logits (softmax is inside the loss function). Channel copying and
normalisation happen INSIDE the models, so the data pipeline, the training code
and the web app all feed the same kind of tensor.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

from . import config as C


class CustomCNN(nn.Module):
    """Input 1xHxW -> 4 x [Conv3x3, BatchNorm, ReLU, MaxPool] with 32/64/128/256
    filters -> global average pooling -> dropout -> linear(6)."""

    def __init__(self, num_classes: int = 6, dropout: float = C.DROPOUT):
        super().__init__()
        chans = [1, 32, 64, 128, 256]
        blocks = []
        for cin, cout in zip(chans[:-1], chans[1:]):
            blocks += [
                nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(chans[-1], num_classes)
        self.register_buffer("mean", torch.tensor(C.GRAY_MEAN).view(1, 1, 1, 1))
        self.register_buffer("std", torch.tensor(C.GRAY_STD).view(1, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))


class GrayToRGBNet(nn.Module):
    """Wraps an ImageNet-style network: copies the gray channel into 3 identical
    channels and applies the ImageNet mean / std before the backbone."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(C.IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(C.IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.expand(-1, 3, -1, -1)
        return self.backbone((x - self.mean) / self.std)


def build_model(name: str, num_classes: int = 6, pretrained: bool | None = None, finetune: str = "all") -> nn.Module:
    """Create a model by name.

    name        custom_cnn | resnet18 | resnet18_scratch | mobilenet_v2
    pretrained  None = decide from the name (resnet18 and mobilenet_v2 use ImageNet
                weights). Pass False to build an empty architecture, for example
                when loading a saved checkpoint.
    finetune    all | head | layer4 (ResNet-18 only). 'head' trains only the new
                final layer, 'layer4' the last residual stage and the new layer.
    """
    if name == "custom_cnn":
        return CustomCNN(num_classes)

    if name in ("resnet18", "resnet18_scratch"):
        use_weights = (name == "resnet18") if pretrained is None else pretrained
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if use_weights else None
        backbone = _load_torchvision(torchvision.models.resnet18, weights)
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        model = GrayToRGBNet(backbone)
        if use_weights:
            _apply_finetune_strategy(backbone, finetune)
        return model

    if name == "mobilenet_v2":
        use_weights = True if pretrained is None else pretrained
        weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1 if use_weights else None
        backbone = _load_torchvision(torchvision.models.mobilenet_v2, weights)
        backbone.classifier[1] = nn.Linear(backbone.last_channel, num_classes)
        return GrayToRGBNet(backbone)

    raise ValueError(f"Unknown model '{name}'. Choose from {C.MODELS}")


def _load_torchvision(ctor, weights):
    try:
        return ctor(weights=weights)
    except Exception as err:  # most often: no internet access to download the weights
        if weights is None:
            raise
        raise RuntimeError(
            "Could not download the ImageNet weights. Turn on Internet access "
            "(Kaggle: Settings > Internet; Colab: works by default) or use "
            "'resnet18_scratch' for a random-initialised ResNet-18.\n"
            f"Original error: {err}"
        ) from err


def _apply_finetune_strategy(backbone: nn.Module, strategy: str) -> None:
    if strategy == "all":
        return
    for p in backbone.parameters():
        p.requires_grad = False
    train_prefixes = {"head": ("fc",), "layer4": ("layer4", "fc")}[strategy]
    for name, p in backbone.named_parameters():
        if name.startswith(train_prefixes):
            p.requires_grad = True


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
