
import sys
from pathlib import Path

import pandas as pd
import torch

# Add project root to Python path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.preprocess import DataConfig, build_dataloaders
from src.models.vgg import VGG_net


# ==============================
# 1. Configuration
# ==============================

IMAGE_SIZE = 224
BATCH_SIZE = 4
NUM_CLASSES = 11

DATA_ROOT = Path(
    "/kaggle/input/datasets/husseinyahia/top-view-scene-classification2"
)

# OLD:
# CHECKPOINT_PATH = (
#     ROOT_DIR / "outputs" / "checkpoints" / "VGG16_best.pt"
# )

# NEW: Fine-tuned checkpoint
CHECKPOINT_PATH = (
    ROOT_DIR / "outputs" / "checkpoints" / "VGG16_finetuned_best.pt"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# ==============================
# 2. Load Test Data
# ==============================

config = DataConfig(
    root_dir=DATA_ROOT,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    num_workers=2,
    val_size=0.2,
    seed=42
)

data = build_dataloaders(config)
id_to_label = data["id_to_label"]

test_loader = data["test_loader"]

print("Test samples:", len(data["test_df"]))


# ==============================
# 3. Load Trained Model
# ==============================

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

model = VGG_net(
    in_channels=3,
    num_classes=NUM_CLASSES
).to(device)

checkpoint = torch.load(
     CHECKPOINT_PATH,
     map_location=device,
     weights_only=False
)

# MODIFIED: Use the following instead of the call above:
# checkpoint = torch.load(
#     CHECKPOINT_PATH,
#     map_location=device,
#     weights_only=False
# )

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("Best checkpoint loaded successfully!")
print("Best Validation Accuracy:", checkpoint["best_accuracy"])


# ==============================
# 4. Make Predictions
# ==============================

image_ids = []
predicted_labels = []

with torch.no_grad():

    for images, batch_image_ids in test_loader:

        images = images.to(device)

        outputs = model(images)

        _, predictions = torch.max(outputs, 1)

        for image_id, prediction in zip(
            batch_image_ids,
            predictions
        ):

            label = id_to_label[int(prediction.item())]

            image_ids.append(image_id)
            predicted_labels.append(label)


# ==============================
# 5. Create Submission CSV
# ==============================

predictions_df = pd.DataFrame({
    "image_id": image_ids,
    "label": predicted_labels
})

sample_path = DATA_ROOT / "Data" / "sample_submission.csv"

sample_submission = pd.read_csv(sample_path)

submission = sample_submission[["image_id"]].merge(
    predictions_df,
    on="image_id",
    how="left",
    validate="one_to_one"
)

if submission["label"].isna().any():
    raise ValueError("Some test images are missing predictions!")

# NEW: Check prediction count
if len(submission) != len(data["test_df"]):
    raise ValueError("Prediction count does not match test image count!")

output_dir = ROOT_DIR / "outputs" / "submissions"
output_dir.mkdir(parents=True, exist_ok=True)

# OLD:
# output_path = output_dir / "VGG16_submission.csv"

# NEW:
output_path = output_dir / "VGG16_finetuned_submission.csv"

submission.to_csv(output_path, index=False)

print("\nSubmission created successfully!")
print("Submission path:", output_path)
print("Submission shape:", submission.shape)
print("\nFirst predictions:")
print(submission.head())
