from pathlib import Path
from sklearn.model_selection import train_test_split
from collections import Counter
import shutil
import csv


# --------------------------------------------------
# 1. DEFINE PROJECT DIRECTORIES
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

CLEANED_DIR = ROOT_DIR / "data" / "cleaned"

TRAINING_SOURCE = CLEANED_DIR / "training"
TESTING_SOURCE = CLEANED_DIR / "testing"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

TRAIN_DIR = PROCESSED_DIR / "train"
VAL_DIR = PROCESSED_DIR / "val"
TEST_DIR = PROCESSED_DIR / "test"

REPORT_DIR = PROCESSED_DIR / "reports"


# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp"
}

VALIDATION_SIZE = 0.20

RANDOM_STATE = 42


# --------------------------------------------------
# 3. GET IMAGE FILES AND THEIR CLASS LABELS
# --------------------------------------------------

def collect_images(directory):

    records = []

    if not directory.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    class_directories = sorted(
        path for path in directory.iterdir()
        if path.is_dir()
    )

    if not class_directories:
        raise ValueError(
            f"No class folders found in {directory}"
        )

    for class_dir in class_directories:

        class_name = class_dir.name

        image_files = [
            path for path in class_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in VALID_EXTENSIONS
        ]

        if not image_files:
            raise ValueError(
                f"No images found in class: {class_name}"
            )

        for image_path in image_files:

            records.append(
                (image_path, class_name)
            )

    return records


# --------------------------------------------------
# 4. COPY IMAGES INTO THEIR RESPECTIVE FOLDERS
# --------------------------------------------------

def copy_images(records, destination):

    for image_path, class_name in records:

        class_destination = destination / class_name

        class_destination.mkdir(
            parents=True,
            exist_ok=True
        )

        destination_path = (
            class_destination / image_path.name
        )

        shutil.copy2(
            image_path,
            destination_path
        )


# --------------------------------------------------
# 5. GENERATE CLASS-WISE IMAGE COUNTS
##stratify=labels used inorder to maintain the same class distribution in both training and validation sets. This is crucial for ensuring that the model sees a representative sample of each class during training and validation, which can lead to better generalization and performance on unseen data.
# --------------------------------------------------

def get_class_counts(records):

    labels = [label for _, label in records]

    return Counter(labels)


def print_split_counts(name, records):

    counts = get_class_counts(records)

    print(f"\n{name}")

    for class_name in sorted(counts):

        print(
            f"{class_name}: {counts[class_name]}"
        )

    print(f"Total images: {len(records)}")


# --------------------------------------------------
# 6. SAVE SPLIT REPORT
# --------------------------------------------------

def save_reports(train_records, val_records, test_records):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    split_records = {
        "train": train_records,
        "validation": val_records,
        "test": test_records
    }

    # Save detailed CSV manifest

    csv_path = REPORT_DIR / "split_manifest.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "split",
            "class",
            "source_image_path"
        ])

        for split_name, records in split_records.items():

            for image_path, class_name in records:

                writer.writerow([
                    split_name,
                    class_name,
                    str(image_path)
                ])

    # Save summary report

    summary_path = REPORT_DIR / "split_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as file:

        file.write("DATASET SPLITTING SUMMARY\n")
        file.write("=" * 40 + "\n\n")

        for split_name, records in split_records.items():

            file.write(f"{split_name.upper()}\n")

            counts = get_class_counts(records)

            for class_name in sorted(counts):

                file.write(
                    f"{class_name}: {counts[class_name]}\n"
                )

            file.write(
                f"Total: {len(records)}\n\n"
            )

        file.write(
            "Validation ratio: 20%\n"
        )

        file.write(
            "Random state: 42\n"
        )

        file.write(
            "Splitting method: Stratified Sampling\n"
        )

    print("\nReports saved successfully.")

    print(f"CSV report: {csv_path}")

    print(f"Summary report: {summary_path}")


# --------------------------------------------------
# 7. MAIN DATA PREPARATION FUNCTION
# --------------------------------------------------

def main():

    print("=" * 50)
    print("DATASET PREPARATION STARTED")
    print("=" * 50)

    # Prevent accidental overwriting

    if PROCESSED_DIR.exists():

        raise FileExistsError(
            f"\nThe processed directory already exists:\n"
            f"{PROCESSED_DIR}\n"
            "Please inspect or rename it before running again."
        )

    # Collect cleaned training images

    training_records = collect_images(
        TRAINING_SOURCE
    )

    # Collect cleaned testing images

    testing_records = collect_images(
        TESTING_SOURCE
    )

    # Verify that both datasets have the same classes

    training_classes = {
        label for _, label in training_records
    }

    testing_classes = {
        label for _, label in testing_records
    }

    if training_classes != testing_classes:

        raise ValueError(
            "Training and testing class folders do not match."
        )

    # Extract labels for stratified splitting

    labels = [
        label for _, label in training_records
    ]

    # Perform stratified 80:20 split

    train_records, val_records = train_test_split(

        training_records,

        test_size=VALIDATION_SIZE,

        random_state=RANDOM_STATE,

        stratify=labels
    )

    # Print dataset statistics

    print_split_counts(
        "TRAINING DATA",
        train_records
    )

    print_split_counts(
        "VALIDATION DATA",
        val_records
    )

    print_split_counts(
        "TESTING DATA",
        testing_records
    )

    # Copy images into processed directories

    print("\nCopying training images...")

    copy_images(
        train_records,
        TRAIN_DIR
    )

    print("Training images copied.")

    print("\nCopying validation images...")

    copy_images(
        val_records,
        VAL_DIR
    )

    print("Validation images copied.")

    print("\nCopying testing images...")

    copy_images(
        testing_records,
        TEST_DIR
    )

    print("Testing images copied.")

    # Generate reports

    save_reports(
        train_records,
        val_records,
        testing_records
    )

    print("\n" + "=" * 50)
    print("DATASET PREPARATION COMPLETED SUCCESSFULLY")
    print("=" * 50)

    print(
        f"\nTotal cleaned images: "
        f"{len(training_records) + len(testing_records)}"
    )

    print(
        f"Training images: {len(train_records)}"
    )

    print(
        f"Validation images: {len(val_records)}"
    )

    print(
        f"Testing images: {len(testing_records)}"
    )


# --------------------------------------------------
# 8. EXECUTE PROGRAM
# --------------------------------------------------

if __name__ == "__main__":

    main()