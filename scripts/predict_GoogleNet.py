import argparse
import sys
from pathlib import Path

# lets "from src..." work when this file is run as a script from a sub-folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.models.GoogleNet import GoogLeNet
from src.preprocess import CLASS_NAMES, DataConfig, build_dataloaders
from train_GoogleNet import BEST_PATH, OUT_DIR, write_submission

FULL_PATH = OUT_DIR / "checkpoints" / "last_googlenet_full.pth"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true",
                        help="use the model trained on 100%% of the labeled data (last_googlenet_full.pth)")
    parser.add_argument("--tta", action="store_true", help="flip/rotate test-time augmentation")
    args = parser.parse_args()

    ckpt_path = FULL_PATH if args.full else BEST_PATH
    if not ckpt_path.exists():
        how = "train_GoogleNet.py --full" if args.full else "train_GoogleNet.py"
        raise SystemExit(f"No saved model at {ckpt_path}. Run {how} first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = DataConfig()
    data = build_dataloaders(config)

    model = GoogLeNet(aux_logits=True, num_classes=len(CLASS_NAMES)).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    filename = "GoogLeNet_full_submission.csv" if args.full else "GoogLeNet_submission.csv"
    (OUT_DIR / "submissions").mkdir(parents=True, exist_ok=True)
    print(f"model: {ckpt_path.name} | TTA: {args.tta} | device: {device}")
    write_submission(model, data["test_loader"], config, device, filename, args.tta)


if __name__ == "__main__":
    main()