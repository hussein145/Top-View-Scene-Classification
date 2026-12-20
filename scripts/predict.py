
import os
from functools import lru_cache
from pathlib import Path

import torch

from src.preprocess import (
    DataConfig,
    ID_TO_LABEL,
    get_eval_transforms
)

from src.models.resnet import ResNet18, ResNet34, ResNet50
from src.models.vgg import VGG_net

from src.models.GoogleNet import GoogLeNet

from src.models.transformer import VisionTransformer
from configs.vit_config import ViTConfig
from src.preprocess import (
    DataConfig,
    CLASS_NAMES,
    ID_TO_LABEL,
    get_eval_transforms
)


# ==========================================
# Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_CONFIG = DataConfig()

EVAL_TF = get_eval_transforms(DATA_CONFIG.image_size)


# ==========================================
# Available Models
# ==========================================

MODELS = {
    "resnet18": lambda: ResNet18(),
    "VGG16_finetuned": lambda: VGG_net(),
    "googlenet": lambda: GoogLeNet(
        aux_logits=True,
        num_classes=len(CLASS_NAMES)
    ),

    "vit": lambda: VisionTransformer(
        ViTConfig(),
        DATA_CONFIG
    ),
}


# ==========================================
# Find Checkpoint
# ==========================================

def find_checkpoint(name):

    possible_names = [
        f"{name}_best.pt",
        f"{name}_best.pth",
        f"best_{name}.pt",
        f"best_{name}.pth",
    ]

    for filename in possible_names:

        path = CKPT_DIR / filename

        if path.exists():
            return path

    return None


# ==========================================
# Available Models
# ==========================================

def available_models():

    return [
        name
        for name in MODELS
        if find_checkpoint(name) is not None
    ]


# ==========================================
# Load Model
# ==========================================

@lru_cache(maxsize=None)
def load_model(name):

    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")

    checkpoint_path = find_checkpoint(name)

    if checkpoint_path is None:
        raise FileNotFoundError(
            f"No checkpoint found for {name}"
        )

    model = MODELS[name]().to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    return model.eval()


# ==========================================
# Predict
# ==========================================

def predict(image, name):

    x = EVAL_TF(
        image.convert("RGB")
    ).unsqueeze(0).to(DEVICE)

    model = load_model(name)

    with torch.no_grad():

        outputs = model(x)

        pred = outputs.argmax(dim=1).item()

    return ID_TO_LABEL[pred]
