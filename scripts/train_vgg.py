
import os
import sys
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR


# Add project root to Python path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))


from src.preprocess import DataConfig, build_dataloaders
from src.models.vgg import VGG_net


# ==============================
# 1. Reproducibility
# ==============================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==============================
# 2. Training Configuration
# ==============================

IMAGE_SIZE = 224
BATCH_SIZE = 4
#NUM_EPOCHS = 20
#LEARNING_RATE = 0.0001
NUM_EPOCHS = 15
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
print("Image Size:", IMAGE_SIZE)
print("Batch Size:", BATCH_SIZE)
print("Epochs:", NUM_EPOCHS)
print("Learning Rate:", LEARNING_RATE)


# ==============================
# 3. Load Dataset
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
# 4. Create Model
# ==============================

model = VGG_net(
    in_channels=3,
    num_classes=NUM_CLASSES
).to(device)

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

checkpoint_dir = ROOT_DIR / "outputs" / "checkpoints"
checkpoint_dir.mkdir(parents=True, exist_ok=True)


checkpoint_path = checkpoint_dir / "VGG16_best.pt"

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

for param_group in optimizer.param_groups:
    param_group["lr"] = LEARNING_RATE

best_accuracy = checkpoint["best_accuracy"]
start_epoch = checkpoint["epoch"]

scheduler = CosineAnnealingLR(
    optimizer,
    T_max=NUM_EPOCHS,
    eta_min=0.000001
)


# ==============================
# 5. Checkpoint Directory

# ==============================

#checkpoint_dir = ROOT_DIR / "outputs" / "checkpoints"
#checkpoint_dir.mkdir(parents=True, exist_ok=True)

#best_accuracy = 0.0


# ==============================
# 6. Training Loop
# ==============================

PATIENCE = 5
epochs_without_improvement = 0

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
            #checkpoint_dir / "VGG16_best.pt"
            checkpoint_dir / "VGG16_finetuned_best.pt"
        )

        print("Best model saved!")


print("\n" + "=" * 50)
print("Training Finished!")
print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
print("=" * 50)
