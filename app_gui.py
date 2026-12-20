"""Top-view scene classifier - new GUI.

Run it from the repo root:

    streamlit run app_gui.py

A single self-contained file: checkpoint discovery, per-model loading, TTA,
ensembles and the Streamlit UI. app.py and every other existing file are left
untouched.

Per-model contracts, read from the training scripts in this repo
(outputs/checkpoints is where every training script saves):

  model              file(s) in outputs/checkpoints        saved as              input size
  resnet18           resnet18_best.pt                     raw state_dict         256
  resnet34           resnet34_best.pt                     raw state_dict         256
  resnet50           resnet50_best.pt                     raw state_dict         256
  googlenet          best_googlenet.pth                   raw state_dict         256
                     last_googlenet_full.pth              raw state_dict         256
  vit                vit_best.pth                         raw state_dict         256
  vgg16              VGG16_best.pt                        {"model_state_dict"}   224
                     VGG16_finetuned_best.pt              {"model_state_dict"}   224
  convnext_tiny      convnext_tiny.pt / _full.pt          raw state_dict         256
  convnext_small     convnext_small.pt / _full.pt         raw state_dict         256
  efficientnet_v2_s  efficientnet_v2_s.pt / _full.pt      raw state_dict         256
  swin_t             swin_t.pt / _full.pt                 raw state_dict         224

Why the sizes differ: VGG16 flattens 512x7x7 into a 4096-wide layer, so 224 is
hard-coded by the architecture (256 raises a shape error). ViT builds its
position embedding from DataConfig.image_size (256 -> 256 patches + 1 token).
GoogLeNet, ResNet and the torchvision models are all trained at 256.

Checkpoints are read with torch.load(weights_only=True) only: a file that needs
the full pickle loader is refused instead of being deserialised.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from scripts.compare import compare
from src.preprocess import CLASS_NAMES, ID_TO_LABEL, get_eval_transforms

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "submissions"

CHECKPOINT_SUFFIXES = {".pt", ".pth", ".ckpt"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

NUM_CLASSES = len(CLASS_NAMES)

# How many images go through the network at once. Small on purpose: the app is
# usually run on CPU, and 8 images of 256x256 keep memory flat.
DEFAULT_BATCH_SIZE = 8

# TTA = the same 8 views the repo's own predictors use: the image and its
# horizontal flip, each rotated 0/90/180/270 degrees.
TTA_VIEWS = 8


class CheckpointError(RuntimeError):
    """A checkpoint file could not be matched to a model or loaded into it."""


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    key: str
    aliases: Tuple[str, ...]
    image_size: int
    build: Callable[[], torch.nn.Module]
    saved_as: str
    note: str = ""


def _resnet(which: str) -> Callable[[], torch.nn.Module]:
    def build() -> torch.nn.Module:
        from src.models.resnet import ResNet18, ResNet34, ResNet50

        return {"resnet18": ResNet18, "resnet34": ResNet34, "resnet50": ResNet50}[which]()

    return build


def _googlenet() -> torch.nn.Module:
    from src.models.GoogleNet import GoogLeNet

    return GoogLeNet(aux_logits=True, num_classes=NUM_CLASSES)


def _vgg16() -> torch.nn.Module:
    from src.models.vgg import VGG_net

    return VGG_net(in_channels=3, num_classes=NUM_CLASSES)


def _vit() -> torch.nn.Module:
    from configs.vit_config import ViTConfig
    from src.models.transformer import VisionTransformer
    from src.preprocess import DataConfig

    return VisionTransformer(ViTConfig(), DataConfig())


def _torchvision(name: str) -> Callable[[], torch.nn.Module]:
    """Same heads train_FT.py builds, without downloading pretrained weights."""

    def build() -> torch.nn.Module:
        from torch import nn
        from torchvision import models

        model = getattr(models, name)(weights=None)
        if name in ("convnext_tiny", "convnext_small"):
            model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
        elif name == "efficientnet_v2_s":
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
        elif name == "swin_t":
            model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
        return model

    return build


MODEL_SPECS: Tuple[ModelSpec, ...] = (
    ModelSpec("resnet18", ("resnet18", "resnet 18"), 256, _resnet("resnet18"), "raw state_dict"),
    ModelSpec("resnet34", ("resnet34", "resnet 34"), 256, _resnet("resnet34"), "raw state_dict"),
    ModelSpec("resnet50", ("resnet50", "resnet 50"), 256, _resnet("resnet50"), "raw state_dict"),
    ModelSpec("googlenet", ("googlenet", "google net"), 256, _googlenet, "raw state_dict"),
    ModelSpec("vit", ("vit", "vision transformer"), 256, _vit, "raw state_dict"),
    ModelSpec(
        "vgg16",
        ("vgg16", "vgg 16", "vgg"),
        224,
        _vgg16,
        '{"model_state_dict"}',
        "224 is fixed by the 512x7x7 -> 4096 layer",
    ),
    ModelSpec("convnext_tiny", ("convnext tiny", "convnexttiny"), 256, _torchvision("convnext_tiny"), "raw state_dict"),
    ModelSpec("convnext_small", ("convnext small", "convnextsmall"), 256, _torchvision("convnext_small"), "raw state_dict"),
    ModelSpec("efficientnet_v2_s", ("efficientnet v2 s", "efficientnetv2s", "efficientnet"), 256, _torchvision("efficientnet_v2_s"), "raw state_dict"),
    ModelSpec("swin_t", ("swin t", "swint", "swin"), 224, _torchvision("swin_t"), "raw state_dict"),
)

SPECS_BY_KEY: Dict[str, ModelSpec] = {spec.key: spec for spec in MODEL_SPECS}


@dataclass(frozen=True)
class CheckpointEntry:
    """One checkpoint file on disk, matched to the architecture it was trained as."""

    path: Path
    spec: ModelSpec
    variant: str = ""
    display: str = ""

    @property
    def label(self) -> str:
        return f"{self.spec.key} · {self.path.name}"

    @property
    def short_label(self) -> str:
        """What the model picker shows: the architecture, plus the variant when
        the folder holds more than one checkpoint for it."""
        return self.display or self.spec.key

    @property
    def image_size(self) -> int:
        return self.spec.image_size


@dataclass(frozen=True)
class UnknownCheckpoint:
    path: Path
    reason: str

    @property
    def label(self) -> str:
        return self.path.name


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _alias_matches(stem: str, alias: str) -> bool:
    """True when the alias appears in the file name as whole words."""
    haystack = f" {_normalise(stem)} "
    needle = f" {_normalise(alias)} "
    return needle in haystack


def spec_for_filename(filename: str) -> Optional[ModelSpec]:
    """Map a checkpoint file name to the architecture that produced it.

    Longest alias wins, so "convnext_tiny" is not claimed by a "convnext" style
    alias and "best_googlenet" is not claimed by anything else.
    """
    path = Path(filename)
    if path.suffix.lower() not in CHECKPOINT_SUFFIXES:
        return None
    stem = path.stem
    best: Optional[Tuple[int, ModelSpec]] = None
    for spec in MODEL_SPECS:
        for alias in spec.aliases:
            if _alias_matches(stem, alias):
                length = len(_normalise(alias))
                if best is None or length > best[0]:
                    best = (length, spec)
    return best[1] if best else None


def _variant(filename: str) -> str:
    stem = _normalise(Path(filename).stem)
    for word in ("finetuned", "full", "last", "best"):
        if word in stem.split():
            return word
    return ""


def discover_checkpoints(
    folder: Path | str = DEFAULT_CKPT_DIR,
) -> Tuple[List[CheckpointEntry], List[UnknownCheckpoint]]:
    """Scan a folder for checkpoints and pair each one with its architecture.

    Files that do not match a known architecture are returned separately so the
    GUI can show them instead of silently ignoring them.
    """
    folder = Path(folder)
    entries: List[CheckpointEntry] = []
    unknown: List[UnknownCheckpoint] = []

    if not folder.is_dir():
        return entries, unknown

    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in CHECKPOINT_SUFFIXES:
            continue
        spec = spec_for_filename(path.name)
        if spec is None:
            unknown.append(UnknownCheckpoint(path, "file name does not match a known architecture"))
            continue
        entries.append(CheckpointEntry(path=path, spec=spec, variant=_variant(path.name)))

    order = {spec.key: i for i, spec in enumerate(MODEL_SPECS)}
    entries.sort(key=lambda e: (order[e.spec.key], e.path.name))

    counts: Dict[str, int] = {}
    for entry in entries:
        counts[entry.spec.key] = counts.get(entry.spec.key, 0) + 1

    labelled: List[CheckpointEntry] = []
    used: set = set()
    for entry in entries:
        if counts[entry.spec.key] == 1:
            display = entry.spec.key
        elif entry.variant:
            display = f"{entry.spec.key} ({entry.variant})"
        else:
            display = f"{entry.spec.key} ({entry.path.stem})"
        if display in used:
            display = f"{entry.spec.key} ({entry.path.stem})"
        used.add(display)
        labelled.append(
            CheckpointEntry(path=entry.path, spec=entry.spec, variant=entry.variant, display=display)
        )

    unknown.sort(key=lambda u: u.path.name)
    return labelled, unknown


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

_PREFIXES = ("module.", "model.", "ema.", "_orig_mod.")


def _torch_load(path: Path):
    """Read a checkpoint with the safe loader only.

    weights_only=True accepts plain tensors and simple Python values, which
    covers both formats this project saves: a raw state_dict, and the nested
    {"model_state_dict", "epoch", "best_accuracy"} dict from train_vgg.py.
    A file that needs the full pickle loader is refused instead of being
    deserialised, because discovery loads files found in the folder by name.
    """
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise CheckpointError(
            "this torch version has no safe loader (weights_only); upgrade torch"
        ) from exc
    except Exception as exc:
        raise CheckpointError(
            f"refused by the safe loader ({type(exc).__name__}: {exc})"
        ) from exc


def extract_state_dict(raw) -> Dict[str, torch.Tensor]:
    """Pull the weights out of whatever the training script saved.

    Handles a raw state_dict, the nested dict train_vgg.py writes
    ({"model_state_dict": ..., "epoch": ..., "best_accuracy": ...}), a generic
    {"state_dict": ...} wrapper, and a saved nn.Module.
    """
    if isinstance(raw, torch.nn.Module):
        return raw.state_dict()

    if isinstance(raw, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            inner = raw.get(key)
            if isinstance(inner, torch.nn.Module):
                return inner.state_dict()
            if isinstance(inner, dict):
                return dict(inner)

        tensors = {k: v for k, v in raw.items() if torch.is_tensor(v)}
        if tensors:
            return tensors

    raise CheckpointError("checkpoint does not contain model weights")


def strip_wrappers(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Drop DataParallel / EMA prefixes that do not belong to the model."""
    keys = list(state_dict)
    if not keys:
        return state_dict
    changed = True
    while changed:
        changed = False
        for prefix in _PREFIXES:
            if all(k.startswith(prefix) for k in keys):
                state_dict = {k[len(prefix):]: v for k, v in state_dict.items()}
                keys = list(state_dict)
                changed = True
                break
    return state_dict


def load_model(entry: CheckpointEntry, device: str | torch.device = "cpu") -> torch.nn.Module:
    """Build the architecture for this entry and load its weights."""
    try:
        model = entry.spec.build()
    except Exception as exc:  # torchvision missing, bad import, ...
        raise CheckpointError(f"{entry.label}: could not build {entry.spec.key} ({exc})") from exc

    try:
        raw = _torch_load(entry.path)
    except CheckpointError as exc:
        raise CheckpointError(f"{entry.label}: {exc}") from exc

    try:
        state_dict = strip_wrappers(extract_state_dict(raw))
    except CheckpointError as exc:
        raise CheckpointError(f"{entry.label}: {exc}") from exc

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise CheckpointError(f"{entry.label}: weights do not fit {entry.spec.key} ({exc})") from exc

    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _transform(size: int):
    return get_eval_transforms(size)


def image_tensor(image: Image.Image, size: int) -> torch.Tensor:
    return _transform(size)(image.convert("RGB"))


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.inference_mode()
def predict_probs(model: torch.nn.Module, batch: torch.Tensor, tta: bool = False) -> torch.Tensor:
    """Class probabilities for a batch. With TTA, the 8 views are averaged."""
    if not tta:
        return model(batch).softmax(dim=1)

    total = 0
    for flipped in (batch, batch.flip(3)):
        for k in range(4):
            total = total + model(torch.rot90(flipped, k, (2, 3))).softmax(dim=1)
    return total / TTA_VIEWS


def list_images(folder: Path | str, recursive: bool = False) -> List[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    walker = folder.rglob("*") if recursive else folder.glob("*")
    files = [p for p in walker if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    return sorted(files, key=lambda p: str(p.relative_to(folder)).lower())


def duplicate_ids(paths: Sequence[Path]) -> List[str]:
    seen: Dict[str, int] = {}
    for path in paths:
        seen[path.stem] = seen.get(path.stem, 0) + 1
    return sorted(stem for stem, count in seen.items() if count > 1)


@dataclass
class FolderPredictions:
    image_ids: List[str]
    probs: np.ndarray  # (n, 11)
    skipped: List[Tuple[str, str]]  # (file name, reason)


def predict_folder(
    paths: Sequence[Path],
    entry: CheckpointEntry,
    device: str = "cpu",
    tta: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress: Optional[Callable[[float, str], None]] = None,
) -> FolderPredictions:
    """Run one model over a list of images, one batch at a time."""
    model = load_model(entry, device)

    ids: List[str] = []
    chunks: List[np.ndarray] = []
    skipped: List[Tuple[str, str]] = []
    total = max(len(paths), 1)

    for start in range(0, len(paths), batch_size):
        window = paths[start:start + batch_size]
        tensors, window_ids = [], []
        for path in window:
            try:
                with Image.open(path) as image:
                    tensors.append(image_tensor(image, entry.image_size))
                window_ids.append(path.stem)
            except Exception as exc:
                skipped.append((path.name, f"{type(exc).__name__}: {exc}"))

        if tensors:
            batch = torch.stack(tensors).to(device)
            probs = predict_probs(model, batch, tta=tta).cpu().numpy()
            chunks.append(probs)
            ids.extend(window_ids)

        if progress is not None:
            done = min(start + len(window), len(paths))
            progress(done / total, f"{entry.spec.key}: {done}/{len(paths)} images")

    matrix = np.concatenate(chunks) if chunks else np.zeros((0, NUM_CLASSES), dtype=np.float32)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return FolderPredictions(image_ids=ids, probs=matrix, skipped=skipped)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

AGGREGATIONS = ("Average probabilities", "Majority vote")


@dataclass
class Aggregated:
    labels: List[str]
    confidence: np.ndarray  # probability of the chosen class, averaged over models
    agreement: np.ndarray  # share of models that voted for the chosen class
    per_model_labels: Dict[str, List[str]]


def aggregate(
    matrices: Sequence[np.ndarray],
    names: Sequence[str],
    mode: str = "Average probabilities",
) -> Aggregated:
    """Combine several models' probability matrices.

    "Average probabilities": mean of the per-model softmax vectors, then argmax.
    This is what train_FT.py's ensemble does.

    "Majority vote": every model votes for its argmax class; the class with the
    most votes wins, and a tie is broken by the highest mean probability.
    """
    if not matrices:
        raise ValueError("no model predictions to combine")

    stack = np.stack(matrices)  # (models, n, classes)
    mean_probs = stack.mean(axis=0)
    votes = stack.argmax(axis=2)  # (models, n)
    n_models, n_items = votes.shape

    per_model_labels = {
        name: [ID_TO_LABEL[int(v)] for v in votes[i]] for i, name in enumerate(names)
    }

    if mode == "Majority vote":
        final = np.empty(n_items, dtype=int)
        for i in range(n_items):
            counts = np.bincount(votes[:, i], minlength=NUM_CLASSES)
            top = counts.max()
            tied = np.flatnonzero(counts == top)
            final[i] = int(tied[np.argmax(mean_probs[i, tied])]) if len(tied) > 1 else int(tied[0])
    else:
        final = mean_probs.argmax(axis=1)

    confidence = mean_probs[np.arange(n_items), final]
    agreement = (votes == final[None, :]).sum(axis=0) / n_models
    labels = [ID_TO_LABEL[int(i)] for i in final]
    return Aggregated(labels, confidence, agreement, per_model_labels)


# ---------------------------------------------------------------------------
# Results -> table / CSV
# ---------------------------------------------------------------------------


def results_table(
    image_ids: Sequence[str],
    aggregated: Aggregated,
    names: Sequence[str],
) -> "pd.DataFrame":
    import pandas as pd

    data = {
        "image_id": list(image_ids),
        "label": aggregated.labels,
        "confidence": np.round(aggregated.confidence, 4),
        "agreement": np.round(aggregated.agreement, 3),
        "n_models": len(names),
    }
    for name in names:
        data[f"pred_{name}"] = aggregated.per_model_labels[name]
    return pd.DataFrame(data)


def submission_frame(table: "pd.DataFrame") -> "pd.DataFrame":
    """Exactly the two columns the repo's submission files use."""
    return table[["image_id", "label"]].copy()


def write_submission(table: "pd.DataFrame", path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    submission_frame(table).to_csv(path, index=False)
    return path


def default_output_path(
    out_dir: Path | str = DEFAULT_OUT_DIR,
    n_models: int = 1,
    tta: bool = False,
    mode: str = "Average probabilities",
) -> Path:
    if n_models > 1:
        stem = f"gui_ensemble{n_models}"
    else:
        stem = "gui_single"
    if mode == "Majority vote" and n_models > 1:
        stem += "_vote"
    if tta:
        stem += "_tta"
    return Path(out_dir) / f"{stem}_submission.csv"


def run_ensemble(
    paths: Sequence[Path],
    entries: Sequence[CheckpointEntry],
    device: str = "cpu",
    tta: bool = False,
    mode: str = "Average probabilities",
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress: Optional[Callable[[float, str], None]] = None,
) -> Tuple["pd.DataFrame", List[Tuple[str, str]]]:
    """Predict a folder with one or more checkpoints and combine the results."""
    if not entries:
        raise ValueError("select at least one model")

    matrices: List[np.ndarray] = []
    names: List[str] = []
    image_ids: Optional[List[str]] = None
    skipped: List[Tuple[str, str]] = []

    for index, entry in enumerate(entries):
        def step(fraction: float, message: str, index=index) -> None:
            if progress is not None:
                progress((index + fraction) / len(entries), message)

        result = predict_folder(
            paths, entry, device=device, tta=tta, batch_size=batch_size, progress=step
        )
        if result.probs.size == 0:
            skipped.extend(result.skipped)
            continue
        if image_ids is None:
            image_ids = result.image_ids
        elif result.image_ids != image_ids:
            raise CheckpointError(
                f"{entry.label}: predicted a different set of images; "
                "a file may have failed to load for one model only"
            )
        matrices.append(result.probs)
        names.append(entry.spec.key if entry.spec.key not in names else entry.label)
        skipped.extend(result.skipped)

    if not matrices or image_ids is None:
        raise CheckpointError("no images could be read from that folder")

    unique_skipped: List[Tuple[str, str]] = []
    seen_names = set()
    for name, reason in skipped:
        if name not in seen_names:
            seen_names.add(name)
            unique_skipped.append((name, reason))
    skipped = unique_skipped

    aggregated = aggregate(matrices, names, mode=mode)
    return results_table(image_ids, aggregated, names), skipped




# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

DEVICE = default_device()

EXAMPLE_NAMES = {
    "googlenet": "best_googlenet.pth",
    "vit": "vit_best.pth",
    "vgg16": "VGG16_best.pt",
    "convnext_tiny": "convnext_tiny.pt",
    "convnext_small": "convnext_small.pt",
    "efficientnet_v2_s": "efficientnet_v2_s.pt",
    "swin_t": "swin_t.pt",
}


@st.cache_resource(show_spinner=False)
def load_cached(path_str: str, modified: float, device: str):
    """Load a checkpoint once per file version."""
    spec = spec_for_filename(Path(path_str).name)
    if spec is None:
        raise CheckpointError(f"{Path(path_str).name}: unknown architecture")
    return load_model(CheckpointEntry(Path(path_str), spec), device)


def model_for(entry: CheckpointEntry):
    return load_cached(str(entry.path), entry.path.stat().st_mtime, DEVICE)


def main():
    st.set_page_config(page_title="Top-View Scene Classifier", page_icon="🛰️", layout="wide")

    st.title("🛰️ Top-View Scene Classifier")
    st.caption(
        "Single image or a whole folder, optional TTA, and an ensemble of the checkpoints you choose."
    )

    with st.sidebar:
        st.subheader("Checkpoints")
        ckpt_dir = st.text_input(
            "Folder",
            value=str(DEFAULT_CKPT_DIR),
            help="Every .pt / .pth in this folder is matched to its architecture by file name.",
        )

        entries, unknown = discover_checkpoints(ckpt_dir)

        if unknown:
            with st.expander(f"⚠️ {len(unknown)} file(s) not recognised", expanded=False):
                st.caption(
                    "These files were skipped because their name does not match a known "
                    "architecture. Rename them as the training scripts do (for example "
                    "`resnet18_best.pt` or `best_googlenet.pth`) to use them."
                )
                for item in unknown:
                    st.write(f"`{item.label}` — {item.reason}")

        if not entries:
            st.error(
                f"No checkpoints found in `{ckpt_dir}`.\n\n"
                "Expected names, as the training scripts save them:\n"
                "- `resnet18_best.pt`, `resnet34_best.pt`, `resnet50_best.pt`\n"
                "- `best_googlenet.pth`, `last_googlenet_full.pth`\n"
                "- `vit_best.pth`\n"
                "- `VGG16_best.pt`, `VGG16_finetuned_best.pt`\n"
                "- `convnext_tiny.pt`, `convnext_small.pt`, `efficientnet_v2_s.pt`, `swin_t.pt`"
            )

        labels = [entry.short_label for entry in entries]
        if entries:
            with st.expander(f"Found {len(entries)} checkpoint(s)", expanded=False):
                st.dataframe(
                    pd.DataFrame(
                        [{"model": e.short_label, "file": e.path.name, "size": e.image_size} for e in entries]
                    ),
                    hide_index=True,
                    use_container_width=True,
                )

        chosen = st.multiselect(
            "Models",
            labels,
            default=labels[:1],
            help="One model gives a plain prediction. Two or more are combined into an ensemble.",
        )
        selected = [entries[labels.index(name)] for name in chosen]

        tta = st.checkbox(
            "TTA",
            value=False,
            help=(
                "Test-time augmentation: each image is predicted 8 times (4 rotations × "
                "with and without a horizontal flip) and the probabilities are averaged. "
                "Slower, usually a little more accurate."
            ),
        )

        mode = st.radio(
            "Ensemble",
            AGGREGATIONS,
            index=0,
            disabled=len(selected) < 2,
            help=(
                "Average probabilities: the softmax vectors are averaged, then the best "
                "class is taken (what train_FT.py's ensemble does).\n\n"
                "Majority vote: each model votes for its own class; the most voted class "
                "wins, ties go to the highest average probability."
            ),
        )

        st.caption(f"Device: **{DEVICE}**")
        if len(selected) < 2:
            st.caption("Aggregation only matters with two or more models.")

    with st.expander("How each model is loaded", expanded=False):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "model": spec.key,
                        "input size": spec.image_size,
                        "checkpoint": spec.saved_as,
                        "file name example": EXAMPLE_NAMES.get(spec.key, f"{spec.key}_best.pt"),
                        "note": spec.note,
                    }
                    for spec in MODEL_SPECS
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "VGG16 takes 224 because its 512×7×7 map is flattened into a 4096-wide layer; "
            "256 raises a shape error. ViT builds its position embedding for 256×256. "
            "Everything else is trained at 256."
        )

    tab_predict, tab_batch, tab_compare = st.tabs(["Predict one image", "Batch folder", "Compare CSVs"])


    # ---------------------------------------------------------------------------
    # Tab 1: one image
    # ---------------------------------------------------------------------------

    with tab_predict:
        file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])

        if file is None:
            st.caption("Pick an image, choose the models in the sidebar, then press Predict.")
        else:
            image = Image.open(file)
            left, right = st.columns([1, 1])

            with left:
                st.image(image, caption=file.name, width=420)

            with right:
                if st.button("Predict", type="primary", disabled=not selected):
                    matrices, names, confidences = [], [], []
                    error = None
                    try:
                        for entry in selected:
                            model = model_for(entry)
                            tensor = image_tensor(image, entry.image_size).unsqueeze(0).to(DEVICE)
                            probs = predict_probs(model, tensor, tta=tta).cpu().numpy()
                            matrices.append(probs)
                            names.append(entry.spec.key)
                            confidences.append(float(probs.max()))
                    except CheckpointError as exc:
                        error = str(exc)

                    if error:
                        st.error(error)
                    else:
                        result = aggregate(matrices, names, mode)
                        m1, m2 = st.columns(2)
                        m1.metric("Prediction", result.labels[0])
                        m2.metric("Confidence", f"{result.confidence[0]:.1%}")
                        st.caption(
                            f"{len(selected)} model(s) · TTA {'on' if tta else 'off'} · "
                            f"agreement {result.agreement[0]:.0%}"
                        )

                        st.dataframe(
                            pd.DataFrame(
                                {
                                    "model": names,
                                    "prediction": [result.per_model_labels[n][0] for n in names],
                                    "confidence": [f"{c:.1%}" for c in confidences],
                                }
                            ),
                            hide_index=True,
                            use_container_width=True,
                        )

                        mean_probs = pd.DataFrame(
                            {
                                "class": CLASS_NAMES,
                                "probability": np.vstack([m[0] for m in matrices]).mean(axis=0),
                            }
                        ).sort_values("probability", ascending=False)
                        st.caption("Top classes")
                        st.dataframe(
                            mean_probs.head(5).assign(probability=lambda d: (d.probability * 100).round(1).astype(str) + "%"),
                            hide_index=True,
                            use_container_width=True,
                        )


    # ---------------------------------------------------------------------------
    # Tab 2: a folder -> submission CSV
    # ---------------------------------------------------------------------------

    with tab_batch:
        st.caption(
            "Every image in the folder is predicted. The CSV has two columns, `image_id` and "
            "`label`, like the repo's submission files: `image_id` is the file name without its "
            "extension, `label` is the predicted class."
        )

        col_a, col_b = st.columns([3, 1])
        folder = col_a.text_input(
            "Folder with images",
            placeholder="/kaggle/input/.../Data/test  or  C:\\data\\test",
        )
        recursive = col_b.checkbox("Include subfolders", value=False)

        paths = list_images(folder, recursive) if folder else []

        if folder and not paths:
            st.warning("No images found there. Supported: jpg, jpeg, png, bmp, webp, tif.")
        elif paths:
            st.write(f"**{len(paths)}** images found")
            st.dataframe(
                pd.DataFrame({"file": [p.name for p in paths[:8]]}),
                hide_index=True,
                use_container_width=True,
            )
            if len(paths) > 8:
                st.caption(f"... and {len(paths) - 8} more")

            duplicates = duplicate_ids(paths)
            if duplicates:
                st.warning(
                    f"{len(duplicates)} file name(s) appear more than once, so their `image_id` "
                    f"will repeat: {', '.join(duplicates[:5])}"
                )

            if st.button("Run predictions", type="primary", disabled=not selected):
                bar = st.progress(0.0, text="starting")

                def report(fraction: float, message: str) -> None:
                    bar.progress(min(max(fraction, 0.0), 1.0), text=message)

                try:
                    table, skipped = run_ensemble(
                        paths,
                        selected,
                        device=DEVICE,
                        tta=tta,
                        mode=mode,
                        progress=report,
                    )
                except (CheckpointError, ValueError) as exc:
                    st.error(str(exc))
                else:
                    st.session_state["batch_table"] = table
                    st.session_state["batch_skipped"] = skipped
                    st.session_state["batch_folder"] = folder
                finally:
                    bar.empty()

        if "batch_table" in st.session_state:
            table = st.session_state["batch_table"]
            skipped = st.session_state.get("batch_skipped", [])
            st.success(f"Predicted {len(table)} images from `{st.session_state.get('batch_folder', '')}`")

            if skipped:
                with st.expander(f"{len(skipped)} file(s) skipped", expanded=False):
                    for name, reason in skipped:
                        st.write(f"`{name}` — {reason}")

            st.dataframe(table.head(100), hide_index=True, use_container_width=True)
            if len(table) > 100:
                st.caption(f"Showing the first 100 of {len(table)} rows; the CSV has all of them.")

            submission = submission_frame(table)
            target = default_output_path(n_models=len(selected), tta=tta, mode=mode)

            col_dl1, col_dl2 = st.columns(2)
            col_dl1.download_button(
                "Download submission CSV (image_id, label)",
                submission.to_csv(index=False),
                file_name=target.name,
                mime="text/csv",
                type="primary",
            )
            col_dl2.download_button(
                "Download detailed CSV (confidence + per-model)",
                table.to_csv(index=False),
                file_name=target.name.replace(".csv", "_details.csv"),
                mime="text/csv",
            )

            st.divider()
            save_path = st.text_input("Save the submission CSV to", value=str(target))
            if st.button("Save to disk"):
                try:
                    written = write_submission(table, save_path)
                except OSError as exc:
                    st.error(f"Could not write {save_path}: {exc}")
                else:
                    st.success(f"Saved {len(table)} rows to {written}")


    # ---------------------------------------------------------------------------
    # Tab 3: compare two CSVs (unchanged from app.py)
    # ---------------------------------------------------------------------------

    with tab_compare:
        st.caption("Both CSVs need an `image_id` column and a `label` (or `prediction`) column.")
        col1, col2 = st.columns(2)
        file_a = col1.file_uploader("Reference CSV (true labels / trusted model)", type="csv", key="a")
        file_b = col2.file_uploader("Predictions CSV (to check)", type="csv", key="b")

        if file_a and file_b and st.button("Compare", type="primary"):
            try:
                res = compare(file_a, file_b)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.success(f"Accuracy: **{res['accuracy']:.2%}**  ({res['correct']} / {res['total']})")

                if res["only_in_a"] or res["only_in_b"]:
                    st.warning(
                        f"{res['only_in_a']} ids only in the reference file, "
                        f"{res['only_in_b']} only in the predictions file (not counted)."
                    )

                st.subheader("Accuracy per class")
                st.dataframe(res["per_class"].style.format({"accuracy": "{:.2%}"}))

                st.subheader(f"Mismatches ({len(res['mismatches'])})")
                st.dataframe(res["mismatches"])
                st.download_button(
                    "Download mismatches CSV",
                    res["mismatches"].to_csv(index=False),
                    "mismatches.csv",
                )


if __name__ == "__main__":
    main()
