import hashlib
from pathlib import Path
from collections import defaultdict
from PIL import Image

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset directories
TRAIN_DIR = BASE_DIR / "data" / "cleaned" / "training"
TEST_DIR = BASE_DIR / "data" / "cleaned" / "testing"

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# -----------------------------------
# 1. Calculate image hash
# -----------------------------------

def calculate_hash(image_path):

    hasher = hashlib.sha256()

    with open(image_path, "rb") as file:

        for chunk in iter(lambda: file.read(4096), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


# -----------------------------------
# 2. Check corrupted images
# -----------------------------------

def check_corrupted_images(directory):

    corrupted = []

    for image_path in directory.rglob("*"):

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        try:

            with Image.open(image_path) as img:
                img.verify()

        except Exception:

            corrupted.append(image_path)

    return corrupted


# -----------------------------------
# 3. Check duplicate images
# -----------------------------------

def find_duplicates(directories):

    image_hashes = defaultdict(list)

    for directory in directories:

        for image_path in directory.rglob("*"):

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:

                image_hash = calculate_hash(image_path)

                image_hashes[image_hash].append(image_path)

            except Exception as error:

                print(f"Error reading {image_path}: {error}")

    duplicates = {
        image_hash: paths
        for image_hash, paths in image_hashes.items()
        if len(paths) > 1
    }

    return duplicates


# -----------------------------------
# 4. Dataset analysis
# -----------------------------------

def analyze_dataset(directory):

    print(f"\nAnalyzing: {directory}")

    if not directory.exists():

        print("Directory does not exist!")
        return

    total_images = 0

    for class_folder in sorted(directory.iterdir()):

        if not class_folder.is_dir():
            continue

        images = [
            file for file in class_folder.iterdir()
            if file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        count = len(images)

        total_images += count

        print(f"Class: {class_folder.name}")
        print(f"Number of images: {count}")

    print("Total images:", total_images)


# -----------------------------------
# 5. Main execution
# -----------------------------------

if __name__ == "__main__":

    print("\n========== DATASET ANALYSIS ==========")

    analyze_dataset(TRAIN_DIR)
    analyze_dataset(TEST_DIR)

    print("\n========== CORRUPTED IMAGE CHECK ==========")

    for directory in [TRAIN_DIR, TEST_DIR]:

        corrupted = check_corrupted_images(directory)

        print(f"\nDirectory: {directory}")
        print("Corrupted images:", len(corrupted))

    print("\n========== DUPLICATE IMAGE CHECK ==========")

    duplicates = find_duplicates([TRAIN_DIR, TEST_DIR])

    print("Number of duplicate groups:", len(duplicates))

    for image_hash, paths in duplicates.items():

        print("\nDuplicate group:")

        for path in paths:
            print(path)

    print("\nDataset quality checking completed!")