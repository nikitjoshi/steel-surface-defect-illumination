"""Central settings for the project.

Everything that defines the experiment (classes, lighting conditions, split
ratios, default preprocessing settings, seeds) lives here so that the proposal,
the code and the README all describe the same thing.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

# Short codes used in the original NEU-CLS file names (Cr_1.bmp, PS_214.bmp ...)
# and long names used by other mirrors (crazing_1.jpg). Keys are lower-case
# letters only, see data.normalise_label().
CLASS_ALIASES = {
    "cr": "crazing",
    "crazing": "crazing",
    "in": "inclusion",
    "inclusion": "inclusion",
    "pa": "patches",
    "patches": "patches",
    "ps": "pitted_surface",
    "pitted": "pitted_surface",
    "pittedsurface": "pitted_surface",
    "rs": "rolled-in_scale",
    "rolledinscale": "rolled-in_scale",
    "rolledin": "rolled-in_scale",
    "sc": "scratches",
    "scratches": "scratches",
}

IMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}

# Stratified split made once on the ORIGINAL images (70 / 15 / 15).
SPLIT_SEED = 42
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# --------------------------------------------------------------------------- #
# Simulated uneven illumination (applied to validation and test copies only)
# --------------------------------------------------------------------------- #
CONDITIONS = [
    "clean",
    "gradient_mild",
    "gradient_strong",
    "shadow_mild",
    "shadow_strong",
    "glare_mild",
    "glare_strong",
]

# Strength is the maximum fraction of brightness removed (gradient, shadow) or
# the peak brightness added relative to full scale (glare).
ILLUMINATION_PARAMS = {
    "gradient_mild": {"kind": "gradient", "strength": 0.40},
    "gradient_strong": {"kind": "gradient", "strength": 0.75},
    "shadow_mild": {"kind": "shadow", "strength": 0.40, "edge_sigma": 0.06},
    "shadow_strong": {"kind": "shadow", "strength": 0.75, "edge_sigma": 0.06},
    "glare_mild": {"kind": "glare", "strength": 0.50, "radius": 0.18},
    "glare_strong": {"kind": "glare", "strength": 1.20, "radius": 0.22},
}
# Random choices (gradient direction, shadow position/angle, glare centre) are
# drawn from a generator seeded with (ILLUMINATION_SEED, image index, condition)
# so every test set can be re-created exactly.
ILLUMINATION_SEED = 2026

# --------------------------------------------------------------------------- #
# Preprocessing pipelines
# --------------------------------------------------------------------------- #
PIPELINES = ["P0", "P1", "P2"]
PIPELINE_LABELS = {
    "P0": "P0: No preprocessing",
    "P1": "P1: CLAHE",
    "P2": "P2: Retinex (MSR)",
}

# Defaults; scripts/03_pilots.py can replace them with values chosen on the
# validation set (written to outputs/pilots/chosen_params.json).
DEFAULT_PREPROCESS_PARAMS = {
    "P0": {},
    "P1": {"clip_limit": 2.0, "tile_grid": 8},
    "P2": {"sigmas": [15, 50, 150], "n_std": 2.5},
}
PILOT_GRID = {
    "P1": [
        {"clip_limit": 2.0, "tile_grid": 8},
        {"clip_limit": 4.0, "tile_grid": 8},
        {"clip_limit": 2.0, "tile_grid": 4},
        {"clip_limit": 4.0, "tile_grid": 4},
    ],
    "P2": [
        {"sigmas": [10, 30, 80], "n_std": 2.5},
        {"sigmas": [15, 50, 150], "n_std": 2.5},
        {"sigmas": [20, 60, 200], "n_std": 2.5},
    ],
}

# --------------------------------------------------------------------------- #
# Models and training
# --------------------------------------------------------------------------- #
MODELS = ["custom_cnn", "resnet18", "resnet18_scratch", "mobilenet_v2"]
MODEL_LABELS = {
    "custom_cnn": "Custom CNN (from scratch)",
    "resnet18": "ResNet-18 (ImageNet, fine-tuned)",
    "resnet18_scratch": "ResNet-18 (random init)",
    "mobilenet_v2": "MobileNetV2 (ImageNet, fine-tuned)",
}

IMG_SIZE = 224
SEEDS = [0, 1, 2]
BATCH_SIZE = 32
EPOCHS = 30
PATIENCE = 7
WEIGHT_DECAY = 1e-4
LEARNING_RATES = {  # AdamW
    "custom_cnn": 1e-3,
    "resnet18": 3e-4,
    "resnet18_scratch": 1e-3,
    "mobilenet_v2": 3e-4,
}
DROPOUT = 0.4
MAX_ROTATION_DEG = 10.0

# ImageNet statistics (used inside the models; inputs are plain [0, 1] gray)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
GRAY_MEAN = 0.449  # mean of IMAGENET_MEAN
GRAY_STD = 0.226  # mean of IMAGENET_STD

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
DEFAULT_DATA_DIR = ROOT / "data" / "NEU-CLS"
OUTPUT_DIR = ROOT / "outputs"
