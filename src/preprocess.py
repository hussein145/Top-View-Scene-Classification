"""
- 11 classes
- 11,476 labeled training images
- 1,100 test images
- images are RGB JPEGs, 256x256 pixels
- no missing/duplicate IDs
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.model_selection import train_test_split


CLASS_NAMES: List[str] = [
    "baseball_field",
    "beach",
    "dense_residential",
    "farmland",
    "forest",
    "harbor",
    "medium_residential",
    "parking_lot",
    "river",
    "sparse_residential",
    "storage_tanks",
]

# fast lookup tables: name -> id and id -> name.
LABEL_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
ID_TO_LABEL: Dict[int, str] = {i: name for name, i in LABEL_TO_ID.items()}
# these are standard values used to normalize images
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
# this is just a container for settings
@dataclass
class DataConfig:
    root_dir: Path = Path(__file__).resolve().parents[1]
    image_size: int = 256 # resize images
    batch_size: int = 32
    num_workers: int = 2 # how many background processes load data 
    val_size: float = 0.2 # fraction of training data used for validation.
    seed: int = 42 # random seed for reproducible splits.
# build the exact paths
    @property
    def data_dir(self) -> Path:
        return self.root_dir / "Data"
    @property
    def train_images_dir(self) -> Path:
        return self.data_dir / "data"
    @property
    def test_images_dir(self) -> Path:
        return self.data_dir / "test"
    @property
    def labels_csv(self) -> Path:
        return self.data_dir / "labels.csv"
    @property
    def test_csv(self) -> Path:
        return self.data_dir / "test.csv"
    @property
    def sample_submission_csv(self) -> Path:
        return self.data_dir / "sample_submission.csv"

# read the labels.csv file and validate it. Returns a DataFrame with columns:
# image_id, label, label_id, path
def load_labels(config: DataConfig) -> pd.DataFrame:
    df = pd.read_csv(config.labels_csv)
    # check so failures are easy to understand.
    expected_cols = {"image_id", "label"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"labels.csv is missing columns: {missing}")
    # remove whitespace.
    df["image_id"] = df["image_id"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    unknown = sorted(set(df["label"]) - set(LABEL_TO_ID))
    if unknown:
        raise ValueError(f"Found unknown labels in labels.csv: {unknown}")
    # map class names to integer.
    df["label_id"] = df["label"].map(LABEL_TO_ID).astype(int)
    # build the full image path for each row.
    df["path"] = df["image_id"].apply(
        lambda x: str(config.train_images_dir / f"{x}.jpg")
    )
    # make sure every referenced image exists on disk.
    missing_files = df.loc[~df["path"].apply(lambda p: Path(p).exists()), "path"]
    if not missing_files.empty:
        examples = missing_files.head(5).tolist()
        raise FileNotFoundError(
            f"{len(missing_files)} training images are missing. Examples: {examples}"
        )
    # checks duplicate image IDs.
    if df["image_id"].duplicated().any():
        dups = df.loc[df["image_id"].duplicated(), "image_id"].head().tolist()
        raise ValueError(f"Duplicate image_id values found. Examples: {dups}")
    return df


def load_test_metadata(config: DataConfig) -> pd.DataFrame:
    df = pd.read_csv(config.test_csv)
    if "image_id" not in df.columns:
        raise ValueError("test.csv must contain an 'image_id' column")

    df["image_id"] = df["image_id"].astype(str).str.strip()
    df["path"] = df["image_id"].apply(
        lambda x: str(config.test_images_dir / f"{x}.jpg")
    )
    missing_files = df.loc[~df["path"].apply(lambda p: Path(p).exists()), "path"]
    if not missing_files.empty:
        examples = missing_files.head(5).tolist()
        raise FileNotFoundError(
            f"{len(missing_files)} test images are missing. Examples: {examples}"
        )
    return df

def make_train_val_split(
    df: pd.DataFrame,
    val_size: float = 0.2,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < val_size < 1:
        raise ValueError("val_size must be between 0 and 1")

    train_df, val_df = train_test_split(
            df,
            test_size=val_size,
            random_state=seed,
            stratify=df["label_id"],  # preserve class proportions
        )
    # reset indices so DataLoader indexing is clean.
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    return train_df, val_df


def get_train_transforms(image_size: int = 256) -> transforms.Compose:

    return transforms.Compose([
        # augmentation to generalize the model.
        transforms.Resize((image_size, image_size)),
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        # Exact 0, 90, 180, or 270 degree rotations with zero black corner padding
        transforms.RandomChoice([
            transforms.RandomRotation((0, 0)),
            transforms.RandomRotation((90, 90)),
            transforms.RandomRotation((180, 180)),
            transforms.RandomRotation((270, 270)),
        ]),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])


def get_eval_transforms(image_size: int = 256) -> transforms.Compose:
    # No random augmentation here: evaluation must be deterministic
    # because we want to measure the model's performance on a fixed set of images.
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

class SceneDataset(Dataset):
    # applies transforms on one sample at a time.
    def __init__(
        self,
        df: pd.DataFrame,
        transform: Optional[transforms.Compose] = None,
        has_labels: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.has_labels = has_labels
    def __len__(self) -> int:
        return len(self.df)
    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        # convert to RGB to ensure 3 channels (some images may be grayscale)
        image = Image.open(row["path"]).convert("RGB")
        # apply transforms.
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)
        if self.has_labels:
            # for training/validation data.
            label_id = int(row["label_id"])
            return image, label_id
        # for test data.
        return image, row["image_id"]

def build_dataloaders(config: DataConfig) -> Dict[str, object]:
    # put everything together: load metadata, split train/val, create datasets and dataloaders.
    full_train_df = load_labels(config)
    test_df = load_test_metadata(config)

    train_df, val_df = make_train_val_split(
        full_train_df,
        val_size=config.val_size,
        seed=config.seed,
    )

    train_dataset = SceneDataset(
        train_df,
        transform=get_train_transforms(config.image_size),
        has_labels=True,
    )
    val_dataset = SceneDataset(
        val_df,
        transform=get_eval_transforms(config.image_size),
        has_labels=True,
    )
    test_dataset = SceneDataset(
        test_df,
        transform=get_eval_transforms(config.image_size),
        has_labels=False,
    )

    # DataLoaders handle batching and shuffling.
    # pin_memory=True can speed up CPU->GPU transfer when training on CUDA.
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,          # shuffle training data each epoch
        num_workers=config.num_workers,
        persistent_workers=config.num_workers > 0,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,         # no shuffle for evaluation
        num_workers=config.num_workers,
        persistent_workers=config.num_workers > 0,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,         # keep order stable (we still use image_id)
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )
    return {
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "label_to_id": LABEL_TO_ID,
        "id_to_label": ID_TO_LABEL,
        "class_names": CLASS_NAMES,
    }


def summarize(config: Optional[DataConfig] = None) -> None:
    """Print a quick summary to confirm preprocessing works."""
    config = config or DataConfig()
    bundle = build_dataloaders(config)

    train_df = bundle["train_df"]
    val_df = bundle["val_df"]
    test_df = bundle["test_df"]

    print("=== Dataset summary ===")
    print(f"Project root:      {config.root_dir}")
    print(f"Train images dir:  {config.train_images_dir}")
    print(f"Test images dir:   {config.test_images_dir}")
    print(f"Classes:           {len(CLASS_NAMES)}")
    print(f"Train samples:     {len(train_df)}")
    print(f"Val samples:       {len(val_df)}")
    print(f"Test samples:      {len(test_df)}")
    print()

    print("Train class distribution:")
    print(train_df["label"].value_counts().sort_index().to_string())
    print()
    print("Val class distribution:")
    print(val_df["label"].value_counts().sort_index().to_string())
    print()

    # Load one batch to verify shapes and dtypes.
    images, labels = next(iter(bundle["train_loader"]))
    print("One train batch:")
    print(f"  images shape: {tuple(images.shape)}  (batch, channels, height, width)")
    print(f"  labels shape: {tuple(labels.shape)}")
    print(f"  image dtype:  {images.dtype}")
    print(f"  label dtype:  {labels.dtype}")


if __name__ == "__main__":
    summarize()
