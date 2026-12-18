
import os
import sys
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR


# ==============================
# 1. Project Setup
# ==============================

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.preprocess import DataConfig, build_dataloaders
from src.models.vgg import VGG_net


# ==============================
# 2. Reproducibility
# ==============================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==============================
# 3. Training Configuration
# ==============================

IMAGE_SIZE = 224
BATCH_SIZE = 4

# Previous Training From Scratch:
# NUM_EPOCHS = 20
# LEARNING_RATE = 0.0001

# New Fine-tuning Configuration:
NUM_EPOCHS = 10
LEARNING_RATE = 0.00001

NUM_CLASSES = 11

DATA_ROOT = Path(
    "/kaggle/input/datasets/husseinyahia/top-view-scene-classification2"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 50)
print("Training Configuration")
print("=" * 50)
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Image Size:", IMAGE_SIZE)
print("Batch Size:", BATCH_SIZE)
print("Epochs:", NUM_EPOCHS)
print("Learning Rate:", LEARNING_RATE)


# ==============================
# 4. Load Dataset
# ==============================

config = DataConfig(
    root_dir=DATA_ROOT,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    num_workers=2,
    val_size=0.2,
    seed=SEED
)

data = build_dataloaders(config)

train_loader = data["train_loader"]
val_loader = data["val_loader"]

print("\nDataset Information")
print("Training samples:", len(data["train_df"]))
print("Validation samples:", len(data["val_df"]))
print("Number of classes:", NUM_CLASSES)


# ==============================
# 5. Create Model
# ==============================

# Previous Training From Scratch:
# model = VGG_net(
#     in_channels=3,
#     num_classes=NUM_CLASSES
# ).to(device)

# New: Create the same architecture before loading saved weights.
model = VGG_net(
    in_channels=3,
    num_classes=NUM_CLASSES
).to(device)


# ==============================
# 6. Load Previous Checkpoint
# ==============================

checkpoint_dir = ROOT_DIR / "outputs" / "checkpoints"

# Previous checkpoint path:
checkpoint_path = checkpoint_dir / "VGG16_best.pt"

# Check that the checkpoint exists.
if not checkpoint_path.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {checkpoint_path}"
    )

# Load the saved checkpoint.
checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False
)

# Load the previous model weights instead of random weights.
model.load_state_dict(checkpoint["model_state_dict"])

# Restore the previous epoch and best accuracy.
start_epoch = checkpoint["epoch"]
best_accuracy = float(checkpoint["best_accuracy"])

print("\nPrevious Checkpoint Loaded!")
print("Previous Epoch:", start_epoch)
print(f"Previous Best Accuracy: {best_accuracy:.2f}%")


# ==============================
# 7. Loss, Optimizer and Scheduler
# ==============================

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# Previous Training:
# optimizer = AdamW(
#     model.parameters(),
#     lr=LEARNING_RATE,
#     weight_decay=0.0001
# )

# New: Use a fresh optimizer with a smaller learning rate.
# We are fine-tuning an already trained model.
optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

# Previous Training:
# scheduler = CosineAnnealingLR(
#     optimizer,
#     T_max=NUM_EPOCHS,
#     eta_min=0.000001
# )

# New scheduler for the fine-tuning stage.
scheduler = CosineAnnealingLR(
    optimizer,
    T_max=NUM_EPOCHS,
    eta_min=0.0000001
)


# ==============================
# 8. Checkpoint Setup
# ==============================

# Previous Training:
# best_accuracy = 0.0
# best_checkpoint_path = checkpoint_dir / "VGG16_best.pt"

# New: Save fine-tuned results separately
# to avoid overwriting the original checkpoint.

best_checkpoint_path = (
    checkpoint_dir / "VGG16_finetuned_best.pt"
)

# Save the starting checkpoint as the initial best model.
torch.save(
    {
        "epoch": start_epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_accuracy": best_accuracy,
    },
    best_checkpoint_path
)

print("\nInitial Checkpoint Saved!")
print("Checkpoint:", best_checkpoint_path)


# ==============================
# 9. Training Loop
# ==============================

# Previous Training From Scratch:
# for epoch in range(NUM_EPOCHS):

# New: Continue counting from the saved epoch.
for epoch in range(start_epoch, start_epoch + NUM_EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_accuracy = 100 * correct / total
    train_loss = running_loss / len(train_loader)


    # ==============================
    # Validation
    # ==============================

    model.eval()

    val_correct = 0
    val_total = 0
    val_loss = 0.0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_accuracy = 100 * val_correct / val_total
    val_loss = val_loss / len(val_loader)

    scheduler.step()


    # ==============================
    # Print Epoch Results
    # ==============================

    print(
        f"\nEpoch [{epoch + 1}/{start_epoch + NUM_EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy:.2f}%"
    )


    # ==============================
    # Save Best Model
    # ==============================

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_accuracy": best_accuracy,
            },
            best_checkpoint_path
        )

        print("New Best Model Saved!")

        print("Best Accuracy:", best_accuracy)
        print("Checkpoint:", best_checkpoint_path)


# ==============================
# 10. Training Finished
# ==============================

print("\n" + "=" * 50)
print("Fine-tuning Finished!")
print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
print("Best Checkpoint:", best_checkpoint_path)
print("=" * 50)
