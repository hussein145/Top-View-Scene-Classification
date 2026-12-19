import sys
from pathlib import Path

# ==========================================
# 1. Project paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

# Dataset path on Kaggle (read-only)
DATA_ROOT = Path(
    "/kaggle/input/datasets/husseinyahia/top-view-scene-classification2"
)

# Checkpoint saved during training
CHECKPOINT_PATH = (
    PROJECT_ROOT / "outputs" / "checkpoints" / "vit_best.pth"
)

# Submission output directory
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "submissions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUBMISSION_PATH = OUTPUT_DIR / "ViT_submission.csv"


# ==========================================
# 2. Imports
# ==========================================

import torch
import pandas as pd

from src.preprocess import DataConfig, build_dataloaders
from src.models.transformer import VisionTransformer
from configs.vit_config import ViTConfig


# ==========================================
# 3. Configuration
# ==========================================

IMAGE_SIZE = 256
BATCH_SIZE = 32
NUM_WORKERS = 2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 4. Load test data
# ==========================================

def load_test_data():

    data_config = DataConfig(
        root_dir=DATA_ROOT,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        val_size=0.2,
        seed=42,
    )

    data = build_dataloaders(data_config)

    test_loader = data["test_loader"]
    id_to_label = data["id_to_label"]
    test_df = data["test_df"]

    return data_config, test_loader, id_to_label, test_df


# ==========================================
# 5. Load trained ViT model
# ==========================================

def load_trained_model(data_config):

    vit_config = ViTConfig()

    model = VisionTransformer(
        vit_config,
        data_config
    ).to(DEVICE)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    model.eval()

    return model


# ==========================================
# 6. Make predictions
# ==========================================

def make_predictions(model, test_loader, id_to_label):

    image_ids = []
    predicted_labels = []

    model.eval()

    with torch.no_grad():

        for images, batch_image_ids in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            predictions = predictions.cpu().tolist()

            for image_id, prediction in zip(
                batch_image_ids,
                predictions
            ):

                image_ids.append(image_id)

                predicted_labels.append(
                    id_to_label[prediction]
                )

    return pd.DataFrame({
        "image_id": image_ids,
        "label": predicted_labels
    })


# ==========================================
# 7. Create submission file
# ==========================================

def create_submission(predictions):

    sample_submission = pd.read_csv(
        DATA_ROOT / "Data" / "sample_submission.csv"
    )

    submission = sample_submission[["image_id"]].merge(
        predictions,
        on="image_id",
        how="left",
        validate="one_to_one"
    )

    if submission["label"].isna().any():
        raise ValueError(
            "Some test images are missing predictions!"
        )

    if len(submission) != len(sample_submission):
        raise ValueError(
            "Submission size does not match sample submission!"
        )

    submission.to_csv(
        SUBMISSION_PATH,
        index=False
    )

    print("\nSubmission created successfully!")
    print("Saved at:", SUBMISSION_PATH)
    print("\nSubmission preview:")
    print(submission.head())

    return submission


# ==========================================
# 8. Main
# ==========================================

def main():

    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nLoading test data...")

    data_config, test_loader, id_to_label, test_df = (
        load_test_data()
    )

    print("Test images:", len(test_df))
    print("Test batches:", len(test_loader))

    print("\nLoading trained ViT model...")

    model = load_trained_model(data_config)

    print("Model loaded successfully!")

    print("\nMaking predictions...")

    predictions = make_predictions(
        model,
        test_loader,
        id_to_label
    )

    print("Predictions completed!")

    create_submission(predictions)


if __name__ == "__main__":
    main()