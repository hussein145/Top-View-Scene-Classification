"""
Create a submission from the saved GoogLeNet model (no training).
Put this file in src/ and run from the project folder:
    python src/predict_GoogleNet.py
"""
import torch

from src.models.GoogleNet import GoogLeNet
from src.preprocess import CLASS_NAMES, DataConfig, build_dataloaders
from train_GoogleNet import BEST_PATH, write_submission


def main():
    if not BEST_PATH.exists():
        raise SystemExit(f"No saved model at {BEST_PATH}. Run train_GoogleNet.py first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = DataConfig()
    data = build_dataloaders(config)

    model = GoogLeNet(aux_logits=True, num_classes=len(CLASS_NAMES)).to(device)
    model.load_state_dict(torch.load(BEST_PATH, map_location=device, weights_only=True))

    write_submission(model, data["test_loader"], config, device)


if __name__ == "__main__":
    main()
