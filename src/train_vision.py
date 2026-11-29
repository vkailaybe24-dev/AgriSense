"""Hardware-adaptive local fine-tuning of MobileNetV2 on Plant_Doc_Extended + YOLOv8 leaf weights download."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import torch
import torch.nn as nn
from datasets import ClassLabel, DatasetDict, load_dataset
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    MobileNetV2ImageProcessor,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
FINETUNED_DIR = MODELS_DIR / "finetuned_disease_model"
YOLO_DIR = MODELS_DIR / "leaf_yolo"

BASE_MODEL_ID = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
DATASET_ID = "MuzammilMax/Plant_Doc_Extended"
YOLO_REPO_ID = "foduucom/plant-leaf-detection-and-classification"
YOLO_FILENAME = "best.pt"


def download_yolo_leaf_weights() -> Path:
    """Download pretrained YOLOv8 leaf localization weights to models/leaf_yolo/best.pt."""
    YOLO_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_path = Path(
        hf_hub_download(
            repo_id=YOLO_REPO_ID,
            filename=YOLO_FILENAME,
            local_dir=str(YOLO_DIR),
        )
    )
    target_path = YOLO_DIR / YOLO_FILENAME
    assert target_path.exists(), f"Expected YOLOv8 weights at {target_path}, got {downloaded_path}"
    print(f"[YOLOv8] Leaf detector weights ready at: {target_path}")
    return target_path


class HFPlantDocDataset(Dataset):
    """PyTorch Dataset wrapper applying field augmentations on Hugging Face image rows."""

    def __init__(
        self,
        hf_split: Any,
        image_col: str,
        label_col: str,
        label2id: dict[str, int],
        transform: transforms.Compose,
        is_class_label: bool,
    ) -> None:
        self.hf_split = hf_split
        self.image_col = image_col
        self.label_col = label_col
        self.label2id = label2id
        self.transform = transform
        self.is_class_label = is_class_label

    def __len__(self) -> int:
        return len(self.hf_split)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.hf_split[idx]
        image = row[self.image_col].convert("RGB")
        tensor = self.transform(image)
        raw_label = row[self.label_col]
        label_idx = int(raw_label) if self.is_class_label else self.label2id[str(raw_label)]
        return tensor, label_idx


DATASET_CACHE_DIR = PROJECT_ROOT / "data" / "plant_doc_extended"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _download_dataset_windows_safe() -> DatasetDict:
    """Mirror HF ImageFolder repo locally with Windows-safe filenames when OS paths contain '?'."""
    DATASET_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    marker_file = DATASET_CACHE_DIR / ".download_complete"

    if not marker_file.exists():
        print("[Dataset] Detected Windows-invalid characters in HF filenames; downloading with sanitized local names...")
        repo_files = HfApi().list_repo_files(DATASET_ID, repo_type="dataset")
        image_files = [
            f for f in repo_files
            if "/" in f and Path(f.split("?", 1)[0]).suffix.lower() in IMAGE_EXTENSIONS
        ]

        def _fetch_one(client: httpx.Client, idx: int, rel_path: str) -> bool:
            class_name, raw_name = rel_path.split("/", 1)
            safe_class = re.sub(r'[<>:"/\\|?*]', "_", class_name).strip()
            ext = Path(raw_name.split("?", 1)[0]).suffix.lower() or ".jpg"
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw_name).stem)[:50].strip("_") or "img"
            target = DATASET_CACHE_DIR / safe_class / f"{idx:04d}_{stem}{ext}"
            if target.exists() and target.stat().st_size > 0:
                return True
            target.parent.mkdir(parents=True, exist_ok=True)
            url = hf_hub_url(DATASET_ID, filename=rel_path, repo_type="dataset")
            for attempt in range(4):
                try:
                    resp = client.get(url)
                    if resp.status_code == 429 or resp.status_code >= 500:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    target.write_bytes(resp.content)
                    return True
                except httpx.HTTPError:
                    if attempt == 3:
                        return False
                    time.sleep(1.0 * (attempt + 1))
            return False

        completed = 0
        failed = 0
        limits = httpx.Limits(max_connections=8, max_keepalive_connections=8)
        with httpx.Client(follow_redirects=True, timeout=25.0, limits=limits) as client:
            with ThreadPoolExecutor(max_workers=6) as pool:
                futures = [
                    pool.submit(_fetch_one, client, idx, rel_path)
                    for idx, rel_path in enumerate(image_files)
                ]
                for future in as_completed(futures):
                    if future.result():
                        completed += 1
                    else:
                        failed += 1
                    done = completed + failed
                    if done % 250 == 0 or done == len(image_files):
                        print(
                            f"  [Dataset] Progress: {done}/{len(image_files)} "
                            f"(ok={completed}, skipped_err={failed})",
                            flush=True,
                        )
        print(f"[Dataset] Prepared {completed} sanitized images into {DATASET_CACHE_DIR}", flush=True)
        marker_file.write_text(f"downloaded={completed}\nfailed={failed}\n", encoding="utf-8")

    return load_dataset("imagefolder", data_dir=str(DATASET_CACHE_DIR))


def _prepare_dataset() -> tuple[Any, Any, str, str, list[str], bool]:
    """Load Plant_Doc_Extended, resolve train/val splits, and print class statistics."""
    try:
        ds = load_dataset(DATASET_ID)
    except OSError as exc:
        if "WinError 123" in str(exc) or "Invalid argument" in str(exc) or "Errno 22" in str(exc):
            ds = _download_dataset_windows_safe()
        else:
            raise
    if not isinstance(ds, DatasetDict):
        ds = DatasetDict({"train": ds})

    train_split = ds["train"]
    features = train_split.features

    image_col = "image" if "image" in features else next(
        col for col, feat in features.items() if "Image" in type(feat).__name__
    )
    label_col = "label" if "label" in features else next(
        col for col in features.keys() if col != image_col
    )

    label_feature = features[label_col]
    is_class_label = isinstance(label_feature, ClassLabel)
    if is_class_label:
        class_names = list(label_feature.names)
    else:
        unique_labels = sorted({str(val) for val in train_split[label_col]})
        class_names = unique_labels

    if "validation" in ds:
        val_split = ds["validation"]
    elif "test" in ds:
        val_split = ds["test"]
    else:
        split_kwargs: dict[str, Any] = {"test_size": 0.2, "seed": 42}
        if is_class_label:
            split_kwargs["stratify_by_column"] = label_col
        split_ds = train_split.train_test_split(**split_kwargs)
        train_split = split_ds["train"]
        val_split = split_ds["test"]

    print(f"\n[Dataset] {DATASET_ID}")
    print(f"  Train samples: {len(train_split)} | Validation/Test samples: {len(val_split)}")
    print(f"  Total classes: {len(class_names)}")

    counts = Counter(
        class_names[int(v)] if is_class_label else str(v) for v in train_split[label_col]
    )
    print("  Train class distribution:")
    for cls_name in sorted(counts):
        print(f"    - {cls_name}: {counts[cls_name]}")

    return train_split, val_split, image_col, label_col, class_names, is_class_label


def _load_processor() -> Any:
    """Load MobileNetV2 image processor with fallback for transformers v5."""
    try:
        return AutoImageProcessor.from_pretrained(BASE_MODEL_ID)
    except ValueError:
        return MobileNetV2ImageProcessor.from_pretrained(BASE_MODEL_ID)


def _configure_progressive_unfreezing(model: nn.Module) -> None:
    """Freeze early backbone layers; unfreeze last 4 MobileNetV2 blocks (+ conv_1x1) & classifier."""
    for param in model.parameters():
        param.requires_grad = False

    backbone = model.mobilenet_v2
    if hasattr(backbone, "features"):
        for param in backbone.features[-4:].parameters():
            param.requires_grad = True
    elif hasattr(backbone, "layer"):
        for param in backbone.layer[-4:].parameters():
            param.requires_grad = True
        if hasattr(backbone, "conv_1x1"):
            for param in backbone.conv_1x1.parameters():
                param.requires_grad = True

    for param in model.classifier.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[Model] Trainable parameters: {trainable:,} / {total:,} ({100.0 * trainable / total:.1f}%)")


def _evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_cuda: bool,
) -> tuple[float, float]:
    """Compute validation loss and accuracy."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                logits = model(pixel_values=images).logits
                loss = criterion(logits, labels)
            total_loss += float(loss.item()) * labels.size(0)
            preds = logits.argmax(dim=-1)
            correct += int((preds == labels).sum().item())
            total += int(labels.size(0))

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


def train_vision_pipeline() -> None:
    """Download YOLOv8 weights and fine-tune MobileNetV2 on Plant_Doc_Extended."""
    torch.manual_seed(42)
    FINETUNED_DIR.mkdir(parents=True, exist_ok=True)

    download_yolo_leaf_weights()
    train_split, val_split, image_col, label_col, class_names, is_class_label = _prepare_dataset()

    id2label = {i: name for i, name in enumerate(class_names)}
    label2id = {name: i for i, name in enumerate(class_names)}

    processor = _load_processor()
    mean = list(getattr(processor, "image_mean", [0.5, 0.5, 0.5]))
    std = list(getattr(processor, "image_std", [0.5, 0.5, 0.5]))

    train_tfms = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.65, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(25),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    val_tfms = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    train_ds = HFPlantDocDataset(
        train_split, image_col, label_col, label2id, train_tfms, is_class_label
    )
    val_ds = HFPlantDocDataset(
        val_split, image_col, label_col, label2id, val_tfms, is_class_label
    )

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    epochs = 10 if use_cuda else 6
    batch_size = 32 if use_cuda else 16
    print(f"\n[Training] Device: {device} | Epochs: {epochs} | Batch Size: {batch_size}")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=use_cuda
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_cuda
    )

    model = AutoModelForImageClassification.from_pretrained(
        BASE_MODEL_ID,
        num_labels=len(class_names),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    _configure_progressive_unfreezing(model)
    model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=2e-4, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    best_val_acc = -1.0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                logits = model(pixel_values=images).logits
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * labels.size(0)
            preds = logits.argmax(dim=-1)
            correct += int((preds == labels).sum().item())
            total += int(labels.size(0))

        scheduler.step()

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc = _evaluate(model, val_loader, criterion, device, use_cuda)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_accuracy": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": round(val_acc, 4),
            }
        )
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc * 100:.2f}%",
            flush=True,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save_pretrained(str(FINETUNED_DIR))
            processor.save_pretrained(str(FINETUNED_DIR))
            print(f"    -> Saved new best checkpoint ({best_val_acc * 100:.2f}% val acc)", flush=True)

    summary = {
        "dataset": DATASET_ID,
        "base_model": BASE_MODEL_ID,
        "device": str(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "num_classes": len(class_names),
        "best_val_accuracy": round(best_val_acc, 6),
        "history": history,
    }
    summary_path = FINETUNED_DIR / "training_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\n[Done] Best validation accuracy: {best_val_acc * 100:.2f}%")
    print(f"[Done] Fine-tuned model saved to: {FINETUNED_DIR}")


if __name__ == "__main__":
    train_vision_pipeline()
