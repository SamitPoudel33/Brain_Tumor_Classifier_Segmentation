
"""
DATASETS, DATALOADERS AND PROJECT PATHS

Project: Brain Tumor Classification using MRI Images
Architecture: EfficientNet-B0
Classes: Glioma, Meningioma, No Tumor

Dataset structure:
data/processed/
    train/
        glioma/
        meningioma/
        notumor/

    val/
        glioma/
        meningioma/
        notumor/

    test/
        glioma/
        meningioma/
        notumor/

This file:
1. Defines project directories.
2. Loads training, validation and testing datasets.
3. Applies augmentation only to training data.
4. Creates PyTorch DataLoaders.
5. Checks class consistency and class indices.
6. Supports reproducible data shuffling.
7. Calculates class distributions.
8. Calculates class weights.
9. Validates dataset and batch dimensions.
10. Creates required output directories.
"""

from pathlib import Path

import random
import numpy as np
import torch

from torch.utils.data import DataLoader
from torchvision import datasets

from preprocessing.classifier_preprocessing import (
    get_eval_transform,
    get_train_transform
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

OUTPUT_DIR = ROOT / "outputs"

CKPT_DIR = OUTPUT_DIR / "checkpoints"

GRAPH_DIR = OUTPUT_DIR / "graphs"

EVAL_DIR = OUTPUT_DIR / "evaluation"

EXPECTED_CLASSES = (
    "glioma",
    "meningioma",
    "notumor"
)

NUM_CLASSES = len(EXPECTED_CLASSES)

BATCH_SIZE = 32

NUM_WORKERS = 0

RANDOM_SEED = 42

IMAGE_SIZE = 224


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed=RANDOM_SEED):
    """
    Set random seeds for reproducibility.

    Controls:
        Python random
        NumPy
        PyTorch CPU
        PyTorch CUDA
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. CREATE PROJECT DIRECTORIES
# ============================================================

def create_output_directories():
    """
    Create directories required for saving project outputs.
    """

    for directory in (
        CKPT_DIR,
        GRAPH_DIR,
        EVAL_DIR
    ):

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# 4. BUILD DATASETS
# ============================================================

def build_datasets(data_dir=DATA_DIR, flip_prob=0.0):
    """
    Load training, validation and testing datasets.

    Training:
        Preprocessing + augmentation.

    Validation:
        Deterministic preprocessing only.

    Testing:
        Deterministic preprocessing only.

    Returns:
        train_ds, val_ds, test_ds
    """

    data_dir = Path(data_dir)

    # --------------------------------------------------------
    # Check required directories
    # --------------------------------------------------------

    for split in ("train", "val", "test"):

        split_path = data_dir / split

        if not split_path.is_dir():

            raise FileNotFoundError(
                f"Dataset directory not found: {split_path}"
            )

    # --------------------------------------------------------
    # Load training dataset
    # --------------------------------------------------------

    train_ds = datasets.ImageFolder(
        data_dir / "train",
        transform=get_train_transform(
            horizontal_flip_prob=flip_prob
        )
    )

    # --------------------------------------------------------
    # Load validation dataset
    # --------------------------------------------------------

    val_ds = datasets.ImageFolder(
        data_dir / "val",
        transform=get_eval_transform()
    )

    # --------------------------------------------------------
    # Load testing dataset
    # --------------------------------------------------------

    test_ds = datasets.ImageFolder(
        data_dir / "test",
        transform=get_eval_transform()
    )

    # --------------------------------------------------------
    # Check empty datasets
    # --------------------------------------------------------

    for name, dataset in (
        ("Training", train_ds),
        ("Validation", val_ds),
        ("Testing", test_ds)
    ):

        if len(dataset) == 0:

            raise ValueError(
                f"{name} dataset is empty. "
                "Check your dataset folders."
            )

    # --------------------------------------------------------
    # Check expected classes
    # --------------------------------------------------------

    if tuple(train_ds.classes) != EXPECTED_CLASSES:

        raise ValueError(
            f"Unexpected training classes: {train_ds.classes}. "
            f"Expected: {EXPECTED_CLASSES}"
        )

    # --------------------------------------------------------
    # Check class consistency
    # --------------------------------------------------------

    if not (
        train_ds.classes ==
        val_ds.classes ==
        test_ds.classes
    ):

        raise ValueError(
            "Training, validation and testing datasets "
            "have different class names."
        )

    # --------------------------------------------------------
    # Check class index consistency
    # --------------------------------------------------------

    if not (
        train_ds.class_to_idx ==
        val_ds.class_to_idx ==
        test_ds.class_to_idx
    ):

        raise ValueError(
            "Class indices are inconsistent across datasets."
        )

    # --------------------------------------------------------
    # Check that every class has images
    # --------------------------------------------------------

    for name, dataset in (
        ("Training", train_ds),
        ("Validation", val_ds),
        ("Testing", test_ds)
    ):

        counts = class_counts(dataset)

        if np.any(counts == 0):

            raise ValueError(
                f"{name} dataset contains an empty class."
            )

    return train_ds, val_ds, test_ds


# ============================================================
# 5. CREATE DATALOADERS
# ============================================================

def make_loader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    workers=NUM_WORKERS,
    seed=None
):
    """
    Create a PyTorch DataLoader.

    Parameters:
        dataset:
            Dataset to load.

        batch_size:
            Number of images per batch.

        shuffle:
            Randomly shuffle dataset samples.

        workers:
            Number of subprocesses used for data loading.

        seed:
            Random seed for reproducible shuffling.
    """

    if batch_size <= 0:

        raise ValueError(
            "Batch size must be greater than zero."
        )

    if workers < 0:

        raise ValueError(
            "Number of workers cannot be negative."
        )

    if len(dataset) == 0:

        raise ValueError(
            "Cannot create DataLoader for an empty dataset."
        )

    if shuffle and seed is not None:

        generator = torch.Generator()

        generator.manual_seed(seed)

    else:

        generator = None

    return DataLoader(

        dataset=dataset,

        batch_size=batch_size,

        shuffle=shuffle,

        num_workers=workers,

        pin_memory=torch.cuda.is_available(),

        persistent_workers=workers > 0,

        generator=generator,

        drop_last=False

    )


# ============================================================
# 6. CALCULATE CLASS DISTRIBUTION
# ============================================================

def class_counts(dataset):
    """
    Calculate the number of images in each class.

    Returns:
        NumPy array containing class counts.
    """

    return np.bincount(
        dataset.targets,
        minlength=len(dataset.classes)
    )


# ============================================================
# 7. CALCULATE CLASS WEIGHTS
# ============================================================

def class_weights(dataset):
    """
    Calculate inverse-frequency class weights.

    Formula:

        Weight = Total samples /
                 (Number of classes * Samples in class)

    Useful for handling class imbalance.

    Returns:
        PyTorch float32 tensor.
    """

    counts = class_counts(dataset).astype(np.float32)

    if np.any(counts == 0):

        raise ValueError(
            "At least one class has zero training images."
        )

    weights = counts.sum() / (
        len(counts) * counts
    )

    return torch.tensor(
        weights,
        dtype=torch.float32
    )


# ============================================================
# 8. DISPLAY DATASET INFORMATION
# ============================================================

def display_dataset_information(
    train_ds,
    val_ds,
    test_ds
):
    """
    Display dataset sizes, classes and class distributions.
    """

    print("\nDATASET INFORMATION")

    print("----------------------------------------")

    print("Training images:", len(train_ds))

    print("Validation images:", len(val_ds))

    print("Testing images:", len(test_ds))

    print("\nClass names:", train_ds.classes)

    print("Class to index:", train_ds.class_to_idx)

    print("----------------------------------------")

    print("\nCLASS DISTRIBUTION")

    print("----------------------------------------")

    for name, dataset in (
        ("Training", train_ds),
        ("Validation", val_ds),
        ("Testing", test_ds)
    ):

        counts = class_counts(dataset)

        print(f"\n{name}:")

        for class_name, count in zip(
            dataset.classes,
            counts
        ):

            print(f"{class_name}: {count}")

    print("----------------------------------------")


# ============================================================
# 9. VALIDATE DATALOADERS
# ============================================================

def validate_dataloaders(train_loader, val_loader):
    for name, loader in [
        ("train", train_loader),
        ("validation", val_loader),
    ]:
        if len(loader.dataset) == 0:
            raise ValueError(f"{name} dataset is empty.")

    # Keep your existing training-batch validation code below.

    # --------------------------------------------------------
    # Validate a training batch
    # --------------------------------------------------------

    images, labels = next(iter(train_loader))

    print("\nBATCH DIMENSION VALIDATION")

    print("----------------------------------------")

    print("Image batch shape:", images.shape)

    print("Labels shape:", labels.shape)

    print("Image dtype:", images.dtype)

    print("Label dtype:", labels.dtype)

    print("----------------------------------------")

    # --------------------------------------------------------
    # Check image dimensions
    # --------------------------------------------------------

    assert images.ndim == 4, (
        "Images must have four dimensions: "
        "(B, C, H, W)."
    )

    assert images.shape[1:] == (
        3,
        IMAGE_SIZE,
        IMAGE_SIZE
    ), (
        f"Expected image shape (B, 3, {IMAGE_SIZE}, "
        f"{IMAGE_SIZE}), got {images.shape}."
    )

    # --------------------------------------------------------
    # Check label dimensions
    # --------------------------------------------------------

    assert labels.ndim == 1, (
        "Labels must have one dimension."
    )

    assert images.shape[0] == labels.shape[0], (
        "Image and label batch sizes do not match."
    )

    # --------------------------------------------------------
    # Check tensor data types
    # --------------------------------------------------------

    assert images.dtype == torch.float32, (
        "Images must have float32 dtype."
    )

    assert labels.dtype == torch.int64, (
        "Labels must have int64 dtype."
    )

    # --------------------------------------------------------
    # Check numerical validity
    # --------------------------------------------------------

    assert torch.isfinite(images).all(), (
        "Images contain NaN or infinite values."
    )

    # --------------------------------------------------------
    # Check label range
    # --------------------------------------------------------

    assert torch.all(
        (labels >= 0) & (labels < NUM_CLASSES)
    ), (
        "Labels contain invalid class indices."
    )

    print("Dataset and DataLoader validation successful!")


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    # Set random seeds

    set_seed()

    # Create output directories

    create_output_directories()

    # Load datasets

    train_dataset, val_dataset, test_dataset = (
        build_datasets()
    )

    # Display dataset information

    display_dataset_information(
        train_dataset,
        val_dataset,
        test_dataset
    )

    # Create training DataLoader

    train_loader = make_loader(
        dataset=train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        workers=NUM_WORKERS,
        seed=RANDOM_SEED
    )

    # Create validation DataLoader

    val_loader = make_loader(
        dataset=val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        workers=NUM_WORKERS
    )

    # Create testing DataLoader

    test_loader = make_loader(
        dataset=test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        workers=NUM_WORKERS
    )

    # Validate DataLoaders

    validate_dataloaders(
        train_loader,
        val_loader
    )

    # Calculate training class weights

    weights = class_weights(train_dataset)

    print("\nTRAINING CLASS WEIGHTS")

    print("----------------------------------------")

    for class_name, weight in zip(
        train_dataset.classes,
        weights
    ):

        print(f"{class_name}: {weight.item():.4f}")

    print("----------------------------------------")