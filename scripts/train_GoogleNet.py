"""
Train GoogLeNet. Add --full to train on 100% of the labeled data (no validation,
keeps the last epoch) and --tta to average 8 flips/rotations when predicting.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from src.preprocess import CLASS_NAMES, DataConfig, build_dataloaders
from src.models.GoogleNet import GoogLeNet

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
BEST_PATH = OUT_DIR / "checkpoints" / "best_googlenet.pth"


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    """One pass over the data. Trains if an optimizer is given, otherwise only evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, total, preds, targets = 0.0, 0, [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast("cuda", enabled=False):
                if training:
                    aux1, aux2, out = model(images)
                    loss = criterion(out, labels) + 0.3 * (
                        criterion(aux1, labels) + criterion(aux2, labels))
                else:
                    out = model(images)
                    loss = criterion(out, labels)
        if training:
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)
        preds.extend(out.argmax(dim=1).cpu().tolist())
        targets.extend(labels.cpu().tolist())

    accuracy = sum(p == t for p, t in zip(preds, targets)) / total
    return total_loss / total, accuracy, preds, targets


def predict_tta(model, images):
    """Average the 8 flips/rotations of each image (top-view has no fixed 'up')."""
    probs = 0
    for flipped in (images, images.flip(3)):
        for k in range(4):
            probs = probs + model(torch.rot90(flipped, k, (2, 3))).softmax(dim=1)
    return probs / 8


def write_submission(model, loader, config, device,
                     filename="GoogLeNet_submission.csv", tta=False):
    ids, names = [], []
    model.eval()
    with torch.no_grad():
        for images, image_ids in loader:
            images = images.to(device)
            out = predict_tta(model, images) if tta else model(images)
            names += [CLASS_NAMES[i] for i in out.argmax(dim=1).tolist()]
            ids += list(image_ids)

    columns, values = ["image_id", "label"], names
    if config.sample_submission_csv.exists():
        sample = pd.read_csv(config.sample_submission_csv)
        columns = list(sample.columns[:2])
        # if the sample uses numbers for classes, write numbers too
        if pd.api.types.is_integer_dtype(sample[columns[1]]):
            values = [CLASS_NAMES.index(n) for n in names]

    path = OUT_DIR / "submissions" / filename
    pd.DataFrame({columns[0]: ids, columns[1]: values}).to_csv(path, index=False)
    print(f"\nSubmission saved to {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--full", action="store_true",
                        help="train on 100%% of the labeled data, no validation, keep the last epoch")
    parser.add_argument("--tta", action="store_true", help="flip/rotate test-time augmentation")
    args = parser.parse_args()

    torch.manual_seed(42)
    for sub_dir in ("checkpoints", "submissions", "logs"):
        (OUT_DIR / sub_dir).mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = DataConfig(batch_size=args.batch_size, val_size=0.2, num_workers=4)
    data = build_dataloaders(config)
    print(f"device: {device} | train: {len(data['train_dataset'])} | "
          f"test (20%): {len(data['val_dataset'])}")

    if args.full:
        # put the 20% back into training. NOTE: those images keep the validation
        # transform (no augmentation) if preprocess.py gives val_dataset one.
        full = ConcatDataset([data["train_dataset"], data["val_dataset"]])
        data["train_loader"] = DataLoader(
            full, batch_size=args.batch_size, shuffle=True, drop_last=True,
            num_workers=config.num_workers, pin_memory=device == "cuda")
        print(f"FULL mode: training on {len(full)} images (100%), no validation")

    model = GoogLeNet(aux_logits=True, num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best_acc = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, _, _ = run_epoch(
            model, data["train_loader"], criterion, device, optimizer, scaler)
        if args.full:  # nothing left to validate on: just report training progress
            scheduler.step()
            print(f"epoch {epoch:3d}/{args.epochs} | train loss {train_loss:.4f} acc {train_acc:.2%}")
            continue
        test_loss, test_acc, _, _ = run_epoch(model, data["val_loader"], criterion, device)
        scheduler.step()

        mark = ""
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), BEST_PATH)
            mark = "  <- saved"
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                            test_loss=test_loss, test_acc=test_acc))
        pd.DataFrame(history).to_csv(OUT_DIR / "logs" / "history.csv", index=False)
        print(f"epoch {epoch:3d}/{args.epochs} | train loss {train_loss:.4f} acc {train_acc:.2%}"
              f" | test loss {test_loss:.4f} acc {test_acc:.2%}{mark}")

    if args.full:
        torch.save(model.state_dict(), OUT_DIR / "checkpoints" / "last_googlenet_full.pth")
        write_submission(model, data["test_loader"], config, device,
                         "GoogLeNet_full_submission.csv", args.tta)
        return

    # Final report on the 20% split with the best weights
    model.load_state_dict(torch.load(BEST_PATH, map_location=device, weights_only=True))
    _, acc, preds, targets = run_epoch(model, data["val_loader"], criterion, device)
    print(f"\nBest model accuracy on the 20% split: {acc:.2%}\n")
    for i, name in enumerate(CLASS_NAMES):
        hits = [p == t for p, t in zip(preds, targets) if t == i]
        print(f"  {name:20s} {sum(hits) / max(len(hits), 1):7.2%}  ({sum(hits)}/{len(hits)})")

    write_submission(model, data["test_loader"], config, device, tta=args.tta)


if __name__ == "__main__":
    main()