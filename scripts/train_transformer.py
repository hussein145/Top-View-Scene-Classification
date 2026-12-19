
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim

from src.preprocess import DataConfig, build_dataloaders
from src.models.transformer import VisionTransformer
from configs.vit_config import ViTConfig


# ==========================================
# Configuration
# ==========================================

EPOCHS = 20
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4

IMAGE_SIZE = 256
BATCH_SIZE = 32
NUM_WORKERS = 2

# Kaggle dataset path
DATA_ROOT = Path(
    "/kaggle/input/datasets/husseinyahia/top-view-scene-classification2"
)

# Device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Checkpoint path
CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = CHECKPOINT_DIR / "vit_best.pth"


# ==========================================
# Setup Training
# ==========================================

def setup_training():

    # 1. Prepare configurations
    data_config = DataConfig(
        root_dir=DATA_ROOT,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        val_size=0.2,
        seed=42
    )

    vit_config = ViTConfig()

    # 2. Load datasets
    data = build_dataloaders(data_config)

    train_loader = data["train_loader"]
    val_loader = data["val_loader"]

    # 3. Initialize model
    model = VisionTransformer(vit_config, data_config)
    model = model.to(DEVICE)

    # 4. Loss function
    criterion = nn.CrossEntropyLoss()

    # 5. Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    return model, train_loader, val_loader, criterion, optimizer


# ==========================================
# Train One Epoch
# ==========================================

def train_one_epoch(model, train_loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        # Statistics
        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)

        correct_predictions += (predictions == labels).sum().item()
        total_samples += labels.size(0)

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


# ==========================================
# Validation
# ==========================================

def validate(model, val_loader, criterion):

    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            correct_predictions += (predictions == labels).sum().item()
            total_samples += labels.size(0)

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


# ==========================================
# Training Loop
# ==========================================

def train_model(model, train_loader, val_loader, criterion, optimizer):

    best_val_accuracy = 0.0

    for epoch in range(EPOCHS):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion
        )

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_accuracy * 100:.2f}%")

        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")

        # Save best model
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH
            )

            print("Best model saved!")

    print("\nTraining completed!")
    print(f"Best Validation Accuracy: {best_val_accuracy * 100:.2f}%")
    print(f"Checkpoint saved at: {BEST_MODEL_PATH}")


# ==========================================
# Main
# ==========================================

def main():

    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nPreparing data and model...")

    model, train_loader, val_loader, criterion, optimizer = setup_training()

    print("Model initialized successfully!")
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    train_model(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer
    )


if __name__ == "__main__":
    main()
