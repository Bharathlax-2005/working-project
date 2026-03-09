"""
=============================================================================
 data_preprocessing/preprocess.py
 Pig Skin Disease Detection — Data Preprocessing & DataLoader Factory
=============================================================================
 Responsibilities:
   • Define image transforms (augmentation for train, clean for val/test)
   • Build PyTorch ImageFolder datasets
   • Return ready-to-use DataLoaders
=============================================================================
"""

import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ─── Global Constants ─────────────────────────────────────────────────────────
# ⚙️  MODIFY: If you rename / reorder your class folders, update this list.
#             The order MUST match the alphabetical folder order used by
#             torchvision.datasets.ImageFolder.

CLASS_NAMES = [
    "Infected_Viral_Swinepox",                  # 0
    "Infected_Viral_Foot_and_Mouth_Disease",    # 1
    "Infected_Parasitic_Mange",                 # 2
    "Infected_Fungal_Ringworm",                 # 3
    "Infected_Fungal_Ringworm",                 # 4
    "Infected_Environmental_Sunburn",           # 5
    "Infected_Environmental_Dermatitis",        # 6
    "Infected_Bacterial_Greasy_Pig_Disease",    # 7
    "Infected_Bacterial_Erysipelas",            # 8
    "Healthy",                                  # 9
]

NUM_CLASSES = len(CLASS_NAMES)   # 10

# ⚙️  MODIFY: Change image size here if needed (must match model input).
IMAGE_SIZE  = 224

# ⚙️  MODIFY: Adjust batch size based on your GPU memory.
BATCH_SIZE  = 32

# ImageNet statistics — used for pretrained ResNet50 normalisation
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ─── Transform Definitions ────────────────────────────────────────────────────

def get_transforms() -> tuple:
    """
    Build and return (train_transform, val_test_transform).

    Train  → resize + augmentation + normalise
    Val/Test → resize + normalise only (no augmentation)
    """
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        # ── Augmentation ─────────────────────────────────────────────────────
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.2,
            hue=0.05
        ),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        # ─────────────────────────────────────────────────────────────────────
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, val_test_transform


# ─── DataLoader Factory ───────────────────────────────────────────────────────

def get_dataloaders(
    dataset_dir: str,
    batch_size:  int = BATCH_SIZE,
    num_workers: int = 4,
) -> tuple[dict, dict, list]:
    """
    Build DataLoaders for train / valid / test splits.

    Parameters
    ----------
    dataset_dir : str
        Root folder that contains ``train/``, ``valid/``, ``test/`` sub-folders.
        Each sub-folder must have one sub-directory per class.
    batch_size  : int
        Mini-batch size (default = 32).
    num_workers : int
        Number of CPU workers for data loading (default = 4).
        Set to 0 on Windows if you encounter multiprocessing errors.

    Returns
    -------
    dataloaders  : dict  —  {'train': …, 'valid': …, 'test': …}
    dataset_sizes: dict  —  {'train': N, 'valid': N, 'test': N}
    class_names  : list  —  alphabetically-ordered class folder names
    """
    train_tf, val_test_tf = get_transforms()

    # ── Build datasets ────────────────────────────────────────────────────────
    train_dataset = datasets.ImageFolder(
        root=os.path.join(dataset_dir, "train"),
        transform=train_tf,
    )
    valid_dataset = datasets.ImageFolder(
        root=os.path.join(dataset_dir, "valid"),
        transform=val_test_tf,
    )
    test_dataset = datasets.ImageFolder(
        root=os.path.join(dataset_dir, "test"),
        transform=val_test_tf,
    )

    # ── Build DataLoaders ─────────────────────────────────────────────────────
    dataloaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "valid": DataLoader(
            valid_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
    }

    dataset_sizes = {
        "train": len(train_dataset),
        "valid": len(valid_dataset),
        "test":  len(test_dataset),
    }

    class_names = train_dataset.classes  # Detected from folder names

    # ── Informational Output ──────────────────────────────────────────────────
    print("=" * 55)
    print("  Dataset Summary")
    print("=" * 55)
    print(f"  Root       : {dataset_dir}")
    print(f"  Classes    : {class_names}")
    print(f"  Train      : {dataset_sizes['train']:>6} images")
    print(f"  Validation : {dataset_sizes['valid']:>6} images")
    print(f"  Test       : {dataset_sizes['test']:>6} images")
    print(f"  Batch size : {batch_size}")
    print("=" * 55)

    return dataloaders, dataset_sizes, class_names


# ─── Quick sanity-check ───────────────────────────────────────────────────────
if __name__ == "__main__":
    # ⚙️  MODIFY: path if running this file directly
    BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset")
    loaders, sizes, names = get_dataloaders(BASE_DIR)
    imgs, labels = next(iter(loaders["train"]))
    print(f"\nSample batch — images: {imgs.shape}  labels: {labels.shape}")
    print(f"Class index mapping : {names}")
