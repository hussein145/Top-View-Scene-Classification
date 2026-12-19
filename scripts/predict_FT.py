import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from preprocess import (CLASS_NAMES, DataConfig, SceneDataset, get_eval_transforms,
                        load_test_metadata)

SIZES = {"convnext_tiny": 256, "convnext_small": 256, "efficientnet_v2_s": 256, "swin_t": 224}


@dataclass
class KaggleConfig(DataConfig):
    """Your DataConfig, untouched, except the data folder can be pointed anywhere."""
    data_path: Optional[Path] = None

    @property
    def data_dir(self) -> Path:
        return self.data_path or super().data_dir


def build(name, n):
    """Same architectures as train.py, without downloading pretrained weights."""
    if name in ("convnext_tiny", "convnext_small"):
        m = getattr(models, name)(weights=None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n)
    elif name == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    elif name == "swin_t":
        m = models.swin_t(weights=None)
        m.head = nn.Linear(m.head.in_features, n)
    else:
        raise ValueError(name)
    return m


@torch.no_grad()
def predict(model, loader, device, tta):
    """Class probabilities; with --tta, averaged over the 8 flips/rotations of each image."""
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device)
        views = [x.flip(3) if f else x for f in (0, 1)] if tta else [x]
        p, count = 0, 0
        for v in views:
            for k in (range(4) if tta else [0]):
                with torch.autocast(device, enabled=device == "cuda"):
                    p = p + model(torch.rot90(v, k, (2, 3))).float().softmax(1)
                count += 1
        out.append((p / count).cpu().numpy())
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true",
                        help="use the models trained on 100%% of the labeled data (<name>_full.pt)")
    parser.add_argument("--tta", action="store_true", help="flip/rotate test-time augmentation")
    parser.add_argument("--models", default="convnext_tiny,efficientnet_v2_s,swin_t,convnext_small")
    parser.add_argument("--ckpt-dir", default=".", help="folder with the .pt files (train.py --out)")
    parser.add_argument("--out", default=".", help="submissions are written to <out>/submissions")
    parser.add_argument("--data", default=None, help="folder to search for labels.csv / test.csv")
    parser.add_argument("--size", type=int, default=None, help="only if you trained with --size")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.data:
        cfg = KaggleConfig(data_path=next(Path(args.data).rglob("test.csv")).parent)
    else:
        cfg = KaggleConfig()
    test_df = load_test_metadata(cfg)

    probs = {}
    for name in args.models.split(","):
        ckpt = Path(args.ckpt_dir) / (f"{name}_full.pt" if args.full else f"{name}.pt")
        if not ckpt.exists():
            print(f"Skipping {name}: no saved model at {ckpt}")
            continue
        model = build(name, len(CLASS_NAMES)).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        tf = get_eval_transforms(args.size or SIZES[name])
        loader = DataLoader(SceneDataset(test_df, tf, has_labels=False), batch_size=args.batch,
                            shuffle=False, num_workers=2, pin_memory=device == "cuda")
        print(f"model: {ckpt.name} | TTA: {args.tta} | device: {device}")
        probs[name] = predict(model, loader, device, args.tta)
        del model
        torch.cuda.empty_cache()

    if not probs:
        how = "train.py" if args.full else "train.py --no-full"
        raise SystemExit(f"No saved models found in {args.ckpt_dir}. Run {how} first.")

    sub_dir = Path(args.out) / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)
    mean_p = sum(probs.values()) / len(probs)
    filename = "ensemble_full_submission.csv" if args.full else "ensemble_submission.csv"
    pd.DataFrame({"image_id": test_df["image_id"],
                  "label": [CLASS_NAMES[i] for i in mean_p.argmax(1)]}
                 ).to_csv(sub_dir / filename, index=False)
    print(f"Ensemble of {list(probs)} -> {sub_dir / filename}")


if __name__ == "__main__":
    main()