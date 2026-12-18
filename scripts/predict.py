import os
from functools import lru_cache

import torch

from src.preprocess import DataConfig, ID_TO_LABEL, get_eval_transforms
from src.models.resnet import ResNet18, ResNet34, ResNet50
from src.models.GoogleNet import GoogLeNet

MODELS = {
    "resnet18": ResNet18,
    # "resnet34": ResNet34,
    # "resnet50": ResNet50,
    "googlenet": GoogLeNet,
}

CKPT_DIR = "outputs/checkpoints"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EVAL_TF = get_eval_transforms(DataConfig().image_size)


def find_checkpoint(name):
    for f in (f"{name}_best.pt", f"{name}_best.pth", f"best_{name}.pt", f"best_{name}.pth"):
        path = os.path.join(CKPT_DIR, f)
        if os.path.exists(path):
            return path
    return None


def available_models():
    return [n for n in MODELS if find_checkpoint(n)]


@lru_cache(maxsize=None)
def load_model(name):
    model = MODELS[name]().to(DEVICE)
    model.load_state_dict(torch.load(find_checkpoint(name), map_location=DEVICE))
    return model.eval()


def predict(image, name):
    x = EVAL_TF(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred = load_model(name)(x).argmax(dim=1).item()
    return ID_TO_LABEL[pred]