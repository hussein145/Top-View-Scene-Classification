import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.transforms import v2

from preprocess import (CLASS_NAMES, DataConfig, SceneDataset, get_eval_transforms,
                        get_train_transforms, load_labels, load_test_metadata,
                        make_train_val_split)

parser = argparse.ArgumentParser()
parser.add_argument("--data", default=None,
                    help="folder to search for labels.csv (default: <project>/Data from preprocess.py)")
parser.add_argument("--out", default=".")
parser.add_argument("--epochs", type=int, default=25)
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--models", default="convnext_tiny,efficientnet_v2_s,swin_t,convnext_small")
parser.add_argument("--size", type=int, default=None,
                    help="override image size for every model (images are natively 256)")
parser.add_argument("--no-weights", action="store_true", help="skip pretrained weights (testing only)")
parser.add_argument("--full", action=argparse.BooleanOptionalAction, default=True,
                    help="train on 100%% of the labelled data, no validation, keep the last epoch")
parser.add_argument("--ema", type=float, default=0.998, help="EMA decay of the weights")
parser.add_argument("--mix-prob", type=float, default=0.5, help="chance a batch gets CutMix/MixUp")
args, _ = parser.parse_known_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
random.seed(42), np.random.seed(42), torch.manual_seed(42)
N_CLASSES = len(CLASS_NAMES)


@dataclass
class KaggleConfig(DataConfig):
    """Your DataConfig, untouched, except the data folder can be pointed anywhere."""
    data_path: Optional[Path] = None

    @property
    def data_dir(self) -> Path:
        return self.data_path or super().data_dir


def build(name, n):
    w = lambda enum: None if args.no_weights else enum.IMAGENET1K_V1
    if name == "convnext_tiny":
        m = models.convnext_tiny(weights=w(models.ConvNeXt_Tiny_Weights))
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n)
        head = m.classifier[2]
    elif name == "convnext_small":
        m = models.convnext_small(weights=w(models.ConvNeXt_Small_Weights))
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n)
        head = m.classifier[2]
    elif name == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(weights=w(models.EfficientNet_V2_S_Weights))
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
        head = m.classifier[1]
    elif name == "swin_t":
        m = models.swin_t(weights=w(models.Swin_T_Weights))
        m.head = nn.Linear(m.head.in_features, n)
        head = m.head
    else:
        raise ValueError(name)
    return m, head


SETTINGS = { 
    "convnext_tiny": (256, 1e-4, 1e-3),
    "convnext_small": (256, 8e-5, 1e-3),
    "efficientnet_v2_s": (256, 3e-4, 2e-3),
    "swin_t": (224, 1e-4, 1e-3),
}


@torch.no_grad()
def predict(model, loader):
    """Average probabilities over the 8 flips/rotations of each image."""
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device)
        p = 0
        for flipped in (x, x.flip(3)):
            for k in range(4):
                with torch.autocast(device, enabled=device == "cuda"):
                    p = p + model(torch.rot90(flipped, k, (2, 3))).float().softmax(1)
        out.append((p / 8).cpu().numpy())
    return np.concatenate(out)


def fine_tune(name, model, head, train_dl, val_dl, n_val, lrs):
    model = model.to(device)
    head_ids = {id(p) for p in head.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [{"params": backbone, "lr": lrs[0]}, {"params": head.parameters(), "lr": lrs[1]}],
        weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[lrs[0], lrs[1]], total_steps=args.epochs * len(train_dl), pct_start=0.15)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    mixer = v2.RandomChoice([v2.CutMix(num_classes=N_CLASSES), v2.MixUp(num_classes=N_CLASSES)])
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema), use_buffers=True)
    best, path = -1.0, OUT / f"{name}.pt"

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        use_mix = epoch < int(args.epochs * 0.8) 
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            if use_mix and random.random() < args.mix_prob:
                x, y = mixer(x, y)
            opt.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update_parameters(model)
            total += loss.item()

        if args.full: 
            print(f"{name} epoch {epoch + 1}/{args.epochs} loss {total / len(train_dl):.3f}")
            continue

        ema.module.eval()
        correct = 0
        with torch.no_grad():
            for x, y in val_dl:
                with torch.autocast(device, enabled=device == "cuda"):
                    correct += (ema.module(x.to(device)).argmax(1).cpu() == y).sum().item()
        acc = correct / n_val
        if acc > best:
            best = acc
            torch.save(ema.module.state_dict(), path)
        print(f"{name} epoch {epoch + 1}/{args.epochs} loss {total / len(train_dl):.3f} "
              f"val(ema) {acc:.4f} best {best:.4f}")

    if args.full:
        torch.save(ema.module.state_dict(), OUT / f"{name}_full.pt") 
        return ema.module
    ema.module.load_state_dict(torch.load(path, map_location=device))
    return ema.module


def main():
    if args.data:
        cfg = KaggleConfig(data_path=next(Path(args.data).rglob("labels.csv")).parent)
    else:
        cfg = KaggleConfig()
    full_df = load_labels(cfg)
    test_df = load_test_metadata(cfg)
    train_df, val_df = make_train_val_split(full_df, cfg.val_size, cfg.seed)
    if args.full:
        train_df = full_df  
        print(f"FULL mode: train {len(train_df)} (100%), no validation, test {len(test_df)}")
    else:
        print(f"train {len(train_df)}  val {len(val_df)}  test {len(test_df)}")
    y_val = val_df["label_id"].to_numpy()
    tag = "v2_full_" if args.full else "v2_"

    def loader(df, tf, train=False, has_labels=True):
        return DataLoader(SceneDataset(df, tf, has_labels), batch_size=args.batch,
                          shuffle=train, drop_last=train and len(df) > args.batch,
                          num_workers=2, pin_memory=device == "cuda")

    results = {}
    for name in args.models.split(","):
        val_file, test_file = OUT / f"{tag}{name}_val.npy", OUT / f"{tag}{name}_test.npy"
        if not test_file.exists() or (not args.full and not val_file.exists()):
            size, lr_back, lr_head = SETTINGS[name]
            size = args.size or size
            train_tf, eval_tf = get_train_transforms(size), get_eval_transforms(size)
            train_dl = loader(train_df, train_tf, train=True)
            val_dl = loader(val_df, eval_tf)
            test_dl = loader(test_df, eval_tf, has_labels=False)
            try:
                model, head = build(name, N_CLASSES)
            except Exception as e:
                print(f"Skipping {name}: {e}")
                continue
            model = fine_tune(name, model, head, train_dl, val_dl, len(val_df), (lr_back, lr_head))
            if not args.full:
                np.save(val_file, predict(model, val_dl))
            np.save(test_file, predict(model, test_dl))
            del model
            torch.cuda.empty_cache()
        val_p = None if args.full else np.load(val_file)
        results[name] = (val_p, np.load(test_file))
        if not args.full:
            print(f"== {name}: val accuracy {(val_p.argmax(1) == y_val).mean():.4f}")

    if not results:
        raise SystemExit("No model finished. Is Internet turned on?")

    def save(name, probs):
        pd.DataFrame({"image_id": test_df["image_id"],
                      "label": [CLASS_NAMES[i] for i in probs.argmax(1)]}
                     ).to_csv(OUT / name, index=False)

    sub = "submission_full" if args.full else "submission"
    for name, (_, tp) in results.items():
        save(f"{sub}_v2_{name}.csv", tp)
    test_p = sum(r[1] for r in results.values()) / len(results)
    if not args.full:
        val_p = sum(r[0] for r in results.values()) / len(results)
        print(f"== ENSEMBLE val accuracy {(val_p.argmax(1) == y_val).mean():.4f}")
    save(f"{sub}_v2.csv", test_p)
    print("Saved", OUT / f"{sub}_v2.csv")


if __name__ == "__main__":
    main()