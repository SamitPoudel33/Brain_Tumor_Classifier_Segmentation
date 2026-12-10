import hashlib
import shutil
import csv

from pathlib import Path
from collections import defaultdict


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"

CLEANED_DIR = BASE_DIR / "data" / "cleaned"

TRAIN_DIR = RAW_DIR / "Training"

TEST_DIR = RAW_DIR / "testing"

CLEANED_TRAIN_DIR = CLEANED_DIR / "Training"

CLEANED_TEST_DIR = CLEANED_DIR / "testing"

REPORT_DIR = CLEANED_DIR / "reports"


# =====================================================
# 2. CONFIGURATION
# =====================================================

CLASSES = [
    "glioma",
    "meningioma",
    "notumor"
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png"
}


# =====================================================
# 3. CALCULATE SHA-256 HASH
# =====================================================

def calculate_hash(image_path):

    sha256 = hashlib.sha256()

    with open(image_path, "rb") as image:

        for chunk in iter(
            lambda: image.read(4096), b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


# =====================================================
# 4. COLLECT ALL IMAGE FILES
# =====================================================

def collect_images():

    image_records = []

    directories = [
        ("Training", TRAIN_DIR),
        ("Testing", TEST_DIR)
    ]

    for split_name, directory in directories:

        if not directory.exists():

            raise FileNotFoundError(
                f"Dataset directory not found: {directory}"
            )

        for class_name in CLASSES:

            class_dir = directory / class_name

            if not class_dir.exists():

                raise FileNotFoundError(
                    f"Class directory not found: {class_dir}"
                )

            for image_path in sorted(class_dir.iterdir()):

                if image_path.is_file() and (
                    image_path.suffix.lower()
                    in IMAGE_EXTENSIONS
                ):

                    image_records.append({

                        "path": image_path,

                        "split": split_name,

                        "class": class_name

                    })

    return image_records


# =====================================================
# 5. GROUP IMAGES USING SHA-256 HASH
# =====================================================

def find_duplicates(image_records):

    hash_groups = defaultdict(list)

    print("\n========== DUPLICATE DETECTION ==========")

    for index, record in enumerate(image_records, start=1):

        image_path = record["path"]

        image_hash = calculate_hash(image_path)

        record["hash"] = image_hash

        hash_groups[image_hash].append(record)

        if index % 500 == 0:

            print(
                f"Processed {index}/{len(image_records)} images"
            )

    print(
        f"\nTotal images analyzed: {len(image_records)}"
    )

    duplicate_groups = {

        image_hash: records

        for image_hash, records in hash_groups.items()

        if len(records) > 1

    }

    print(
        "Duplicate groups detected:",
        len(duplicate_groups)
    )

    return duplicate_groups, hash_groups


# =====================================================
# 6. CREATE CLEANED DATASET
# =====================================================

def create_cleaned_dataset(hash_groups):

    print("\n========== CLEANING DATASET ==========")

    # Prevent accidental overwriting of previous results.

    if CLEANED_DIR.exists():

        raise FileExistsError(
            f"\nOutput directory already exists: {CLEANED_DIR}\n"
            "Rename or back up the existing cleaned directory "
            "before running this script again."
        )

    CLEANED_TRAIN_DIR.mkdir(parents=True)

    CLEANED_TEST_DIR.mkdir(parents=True)

    REPORT_DIR.mkdir(parents=True)

    total_original = 0

    total_kept = 0

    total_removed = 0

    cross_split_groups = 0

    conflict_groups = 0

    report_records = []

    duplicate_details = []

    for image_hash, records in hash_groups.items():

        total_original += len(records)

        # Determine whether the same image has
        # different class labels.

        labels = set(
            record["class"] for record in records
        )

        splits = set(
            record["split"] for record in records
        )

        # Conflicting labels require manual inspection.

        if len(labels) > 1:

            conflict_groups += 1

            for record in records:

                report_records.append({

                    "image": str(record["path"]),

                    "class": record["class"],

                    "split": record["split"],

                    "hash": image_hash,

                    "status": "QUARANTINED_CLASS_CONFLICT"

                })

            duplicate_details.append({

                "hash": image_hash,

                "reason": "Different class labels",

                "files": records

            })

            continue

        # Prefer Training when an exact duplicate
        # occurs in both Training and Testing.

        # This prevents the same image from appearing
        # in both datasets.

        records = sorted(

            records,

            key=lambda record: (

                0 if record["split"] == "Training" else 1,

                str(record["path"]).lower()

            )

        )

        if len(splits) > 1:

            cross_split_groups += 1

        # Keep only the first occurrence.

        selected_record = records[0]

        original_path = selected_record["path"]

        split_name = selected_record["split"]

        class_name = selected_record["class"]

        # Determine destination.

        if split_name == "Training":

            destination_dir = (
                CLEANED_TRAIN_DIR / class_name
            )

        else:

            destination_dir = (
                CLEANED_TEST_DIR / class_name
            )

        destination_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        destination_path = (
            destination_dir / original_path.name
        )

        # Copy the selected unique image.

        shutil.copy2(
            original_path,
            destination_path
        )

        total_kept += 1

        # Record the selected image.

        report_records.append({

            "image": str(original_path),

            "class": class_name,

            "split": split_name,

            "hash": image_hash,

            "status": "KEPT"

        })

        # Record removed duplicates.

        for duplicate in records[1:]:

            total_removed += 1

            report_records.append({

                "image": str(duplicate["path"]),

                "class": duplicate["class"],

                "split": duplicate["split"],

                "hash": image_hash,

                "status": "REMOVED_DUPLICATE"

            })

            duplicate_details.append({

                "hash": image_hash,

                "reason": "Exact duplicate",

                "files": records

            })

    # =================================================
    # 7. GENERATE CSV REPORT
    # =================================================

    csv_path = REPORT_DIR / "duplicate_report.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        fieldnames = [

            "image",
            "class",
            "split",
            "hash",
            "status"

        ]

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(report_records)

    # =================================================
    # 8. GENERATE TEXT SUMMARY
    # =================================================

    summary_path = REPORT_DIR / "cleaning_summary.txt"

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "BRAIN TUMOR DATASET CLEANING REPORT\n"
        )

        file.write("=" * 50 + "\n\n")

        file.write(
            f"Original images: {total_original}\n"
        )

        file.write(
            f"Unique images kept: {total_kept}\n"
        )

        file.write(
            f"Duplicate images removed: {total_removed}\n"
        )

        file.write(
            f"Cross-split duplicate groups: {cross_split_groups}\n"
        )

        file.write(
            f"Conflicting-label groups: {conflict_groups}\n"
        )

        file.write(
            f"Images quarantined: "
            f"{sum(1 for r in report_records if r['status'] == 'QUARANTINED_CLASS_CONFLICT')}\n"
        )

        file.write("\n")

        file.write(
            f"Training images: "
            f"{sum(1 for r in report_records if r['status'] == 'KEPT' and r['split'] == 'Training')}\n"
        )

        file.write(
            f"Testing images: "
            f"{sum(1 for r in report_records if r['status'] == 'KEPT' and r['split'] == 'Testing')}\n"
        )

        file.write("\n")

        file.write(
            "Cleaning completed.\n"
        )

    # =================================================
    # 9. DISPLAY FINAL RESULTS
    # =================================================

    print("\n========== CLEANING SUMMARY ==========")

    print("Original images:", total_original)

    print("Unique images kept:", total_kept)

    print("Duplicate images removed:", total_removed)

    print("Cross-split duplicate groups:", cross_split_groups)

    print("Conflicting-label groups:", conflict_groups)

    print(
        "Images quarantined:",
        sum(
            1 for r in report_records
            if r["status"] == "QUARANTINED_CLASS_CONFLICT"
        )
    )

    print("\n========== CLEANED DATASET ==========")

    print(
        "Training images:",
        sum(
            1 for r in report_records
            if r["status"] == "KEPT"
            and r["split"] == "Training"
        )
    )

    print(
        "Testing images:",
        sum(
            1 for r in report_records
            if r["status"] == "KEPT"
            and r["split"] == "Testing"
        )
    )

    print("\n========== REPORTS GENERATED ==========")

    print("CSV report:", csv_path)

    print("Summary report:", summary_path)

    print("\nDataset cleaning completed successfully!")


# =====================================================
# 10. MAIN EXECUTION
# =====================================================

if __name__ == "__main__":

    print("\n========================================")

    print("BRAIN TUMOR DATASET CLEANING")

    print("========================================")

    print("\nStep 1: Collecting images...")

    image_records = collect_images()

    print(
        "Total images collected:",
        len(image_records)
    )

    print("\nStep 2: Detecting duplicates...")

    duplicate_groups, hash_groups = find_duplicates(
        image_records
    )

    print("\nStep 3: Creating cleaned dataset...")

    create_cleaned_dataset(hash_groups)

    print("\n========================================")

    print("ALL OPERATIONS COMPLETED")

    print("========================================")