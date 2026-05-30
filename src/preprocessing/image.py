"""
Section 3.1 — Image preprocessing pipeline.

Implements the steps mandated by the assignment brief:
    "Resize and normalize images.
     Apply augmentation techniques such as random cropping, rotations and
     color jitter to improve generalization.
     Convert images to tensors and create batch loaders."

Two transform stacks are produced:

    build_clip_transforms()
        Used at *inference* and for indexing the CLIP+FAISS retrieval store
        (Section 4.1). Resize → centre-crop → ImageNet/CLIP normalisation.

    build_training_transforms()
        Used if the optional CLIP contrastive fine-tuning (Model Design,
        second-choice path) is performed. Adds random crop, rotation and
        colour jitter on top of the inference stack.

The brief lists augmentation as a required preprocessing step, so it is
implemented and demonstrated even though our primary first-choice model
(zero-shot CLIP retrieval) does not consume augmented training data.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms

# Mean/std used by openai/clip-vit-base-patch32 (and the CLIP family).
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_IMAGE_SIZE = 224


def build_clip_transforms(image_size: int = CLIP_IMAGE_SIZE) -> transforms.Compose:
    """Inference-time transform: deterministic resize + centre-crop + normalise."""
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


def build_training_transforms(image_size: int = CLIP_IMAGE_SIZE) -> transforms.Compose:
    """Training-time transform with the augmentation steps named in the brief:
    random cropping, rotations and colour jitter."""
    return transforms.Compose([
        transforms.Resize(
            int(image_size * 1.15),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


class CampusImageDataset(Dataset):
    """Loads images from data/images/<category>/<file>, returns
    (tensor, category_label, file_path) tuples for batch processing."""

    VALID_EXT = {".jpg", ".jpeg", ".png", ".webp"}

    def __init__(self, root: str | Path, transform: transforms.Compose):
        root = Path(root)
        self.root = root
        self.transform = transform
        self.samples: list[tuple[Path, str]] = []
        for cat_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for img_path in sorted(cat_dir.iterdir()):
                if img_path.suffix.lower() in self.VALID_EXT:
                    self.samples.append((img_path, cat_dir.name))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str, str]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label, str(path)


def build_dataloader(
    root: str | Path,
    batch_size: int = 8,
    transform: transforms.Compose | None = None,
    shuffle: bool = False,
    num_workers: int = 0,
) -> tuple[CampusImageDataset, DataLoader]:
    """Convenience factory used by the Section 4.1 indexing script and the
    Section 3 demo."""
    transform = transform or build_clip_transforms()
    dataset = CampusImageDataset(root, transform=transform)

    def collate(
        batch: list[tuple[torch.Tensor, str, str]],
    ) -> tuple[torch.Tensor, list[str], list[str]]:
        tensors = torch.stack([b[0] for b in batch], dim=0)
        labels = [b[1] for b in batch]
        paths = [b[2] for b in batch]
        return tensors, labels, paths

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate,
    )
    return dataset, loader
