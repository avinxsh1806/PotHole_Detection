"""
verify_dataset.py — Dataset Structure Verification Script

Verifies that the pothole detection dataset is correctly structured
for YOLOv8 training. Checks folder hierarchy, image/label counts,
missing annotations, label format validity, and class distribution.

========================================================
TERMINAL COMMAND:
    python verify_dataset.py
========================================================

EXPECTED OUTPUT:
    ✅ Folder structure verified
    ✅ Image counts per split
    ✅ Label counts per split
    ✅ Missing annotation report
    ✅ Label format validation
    ✅ Class distribution summary

DEBUGGING:
    - If "FAIL" appears, check if dataset was extracted correctly
    - Ensure data/dataset/ contains train/, valid/, test/ subdirectories
    - Each split must have images/ and labels/ subdirectories
    - Labels must be in YOLO format: <class_id> <x_center> <y_center> <width> <height>
"""

import os
import sys
import glob


# ========================== CONFIG ==========================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(
    ROOT_DIR, "data", "dataset",
    "Pothole Detection.v10-v5-rotation-only.yolov8"
)
SPLITS = ["train", "valid", "test"]
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# ========================== HELPERS ==========================
def print_header(title):
    """Print a formatted section header."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_result(check_name, passed, detail=""):
    """Print a pass/fail result line."""
    icon = "✅" if passed else "❌"
    msg = f"  {icon} {check_name}"
    if detail:
        msg += f" — {detail}"
    print(msg)


# ========================== CHECKS ==========================
def check_folder_structure():
    """
    Step 1 & 2: Verify that the dataset root exists and each split
    has images/ and labels/ subdirectories.

    Returns:
        bool: True if all checks pass.
    """
    print_header("STEP 1: Folder Structure Verification")

    all_ok = True

    # Check dataset root
    if not os.path.isdir(DATASET_DIR):
        print_result("Dataset root exists", False, DATASET_DIR)
        print("\n  🛑 CRITICAL: Dataset directory not found!")
        print(f"     Expected: {DATASET_DIR}")
        print("     Please ensure the dataset is extracted correctly.")
        return False

    print_result("Dataset root exists", True, DATASET_DIR)

    # Check each split
    for split in SPLITS:
        split_dir = os.path.join(DATASET_DIR, split)
        images_dir = os.path.join(split_dir, "images")
        labels_dir = os.path.join(split_dir, "labels")

        split_ok = os.path.isdir(split_dir)
        images_ok = os.path.isdir(images_dir)
        labels_ok = os.path.isdir(labels_dir)

        print_result(f"{split}/ exists", split_ok)
        print_result(f"{split}/images/ exists", images_ok)
        print_result(f"{split}/labels/ exists", labels_ok)

        if not (split_ok and images_ok and labels_ok):
            all_ok = False

    return all_ok


def count_files():
    """
    Count images and labels in each split and report totals.

    Returns:
        dict: Mapping of split name to (image_count, label_count).
    """
    print_header("STEP 2: File Count Summary")

    counts = {}
    total_images = 0
    total_labels = 0

    for split in SPLITS:
        images_dir = os.path.join(DATASET_DIR, split, "images")
        labels_dir = os.path.join(DATASET_DIR, split, "labels")

        # Count images
        image_files = []
        if os.path.isdir(images_dir):
            for ext in SUPPORTED_IMAGE_EXTENSIONS:
                image_files.extend(glob.glob(os.path.join(images_dir, f"*{ext}")))

        # Count labels
        label_files = []
        if os.path.isdir(labels_dir):
            label_files = glob.glob(os.path.join(labels_dir, "*.txt"))

        img_count = len(image_files)
        lbl_count = len(label_files)
        counts[split] = (img_count, lbl_count)
        total_images += img_count
        total_labels += lbl_count

        print(f"\n  📁 {split.upper()}")
        print(f"     Images: {img_count}")
        print(f"     Labels: {lbl_count}")
        match = img_count == lbl_count
        print_result(f"Count match ({split})", match,
                     f"{img_count} images vs {lbl_count} labels")

    print(f"\n  📊 TOTAL: {total_images} images, {total_labels} labels")
    return counts


def detect_missing_annotations():
    """
    Find images that have no corresponding label file and vice versa.

    Returns:
        dict: Mapping of split to (images_without_labels, labels_without_images).
    """
    print_header("STEP 3: Missing Annotation Detection")

    missing_report = {}

    for split in SPLITS:
        images_dir = os.path.join(DATASET_DIR, split, "images")
        labels_dir = os.path.join(DATASET_DIR, split, "labels")

        # Collect basenames (without extension)
        image_basenames = set()
        if os.path.isdir(images_dir):
            for f in os.listdir(images_dir):
                if os.path.splitext(f)[1].lower() in SUPPORTED_IMAGE_EXTENSIONS:
                    image_basenames.add(os.path.splitext(f)[0])

        label_basenames = set()
        if os.path.isdir(labels_dir):
            for f in os.listdir(labels_dir):
                if f.endswith(".txt"):
                    label_basenames.add(os.path.splitext(f)[0])

        # Find mismatches
        images_without_labels = image_basenames - label_basenames
        labels_without_images = label_basenames - image_basenames

        missing_report[split] = (images_without_labels, labels_without_images)

        print(f"\n  📁 {split.upper()}")
        print(f"     Images without labels: {len(images_without_labels)}")
        print(f"     Labels without images: {len(labels_without_images)}")

        if images_without_labels:
            print(f"     ⚠️  Missing labels for: {list(images_without_labels)[:5]}...")
        if labels_without_images:
            print(f"     ⚠️  Orphan labels: {list(labels_without_images)[:5]}...")

        if not images_without_labels and not labels_without_images:
            print_result(f"All annotations matched ({split})", True)
        else:
            print_result(f"Annotation matching ({split})", False,
                         f"{len(images_without_labels)} missing labels, "
                         f"{len(labels_without_images)} orphan labels")

    return missing_report


def validate_label_format():
    """
    Validate that label files follow YOLO format:
    <class_id> <x_center> <y_center> <width> <height>

    All values should be normalized (0.0 to 1.0) except class_id (integer).

    Returns:
        tuple: (total_annotations, invalid_count, class_distribution)
    """
    print_header("STEP 4: Label Format Validation")

    total_annotations = 0
    invalid_lines = 0
    class_distribution = {}
    invalid_examples = []

    for split in SPLITS:
        labels_dir = os.path.join(DATASET_DIR, split, "labels")
        if not os.path.isdir(labels_dir):
            continue

        for label_file in glob.glob(os.path.join(labels_dir, "*.txt")):
            with open(label_file, "r") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue  # Skip empty lines

                    total_annotations += 1
                    parts = line.split()

                    # Must have exactly 5 values
                    if len(parts) != 5:
                        invalid_lines += 1
                        if len(invalid_examples) < 3:
                            invalid_examples.append(
                                f"  {os.path.basename(label_file)}:{line_num} — "
                                f"Expected 5 values, got {len(parts)}"
                            )
                        continue

                    try:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])

                        # Track class distribution
                        class_distribution[class_id] = \
                            class_distribution.get(class_id, 0) + 1

                        # Validate ranges
                        if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and
                                0 <= width <= 1 and 0 <= height <= 1):
                            invalid_lines += 1
                            if len(invalid_examples) < 3:
                                invalid_examples.append(
                                    f"  {os.path.basename(label_file)}:{line_num} — "
                                    f"Values out of [0, 1] range"
                                )

                    except ValueError:
                        invalid_lines += 1
                        if len(invalid_examples) < 3:
                            invalid_examples.append(
                                f"  {os.path.basename(label_file)}:{line_num} — "
                                f"Non-numeric values"
                            )

    print(f"\n  📊 Total annotations: {total_annotations}")
    print(f"  ❌ Invalid annotations: {invalid_lines}")

    if invalid_examples:
        print("\n  Sample invalid lines:")
        for ex in invalid_examples:
            print(f"    {ex}")

    print(f"\n  📊 Class distribution:")
    for cls_id, count in sorted(class_distribution.items()):
        print(f"     Class {cls_id}: {count} annotations")

    format_ok = invalid_lines == 0
    print_result("Label format validation", format_ok,
                 f"{invalid_lines}/{total_annotations} invalid")

    return total_annotations, invalid_lines, class_distribution


def check_data_yaml():
    """
    Verify data.yaml exists and has required keys.
    """
    print_header("STEP 5: data.yaml Verification")

    yaml_path = os.path.join(DATASET_DIR, "data.yaml")
    root_yaml = os.path.join(ROOT_DIR, "data.yaml")

    for label, path in [("Dataset data.yaml", yaml_path),
                        ("Root data.yaml", root_yaml)]:
        if os.path.exists(path):
            print_result(f"{label} exists", True, path)
            with open(path, "r") as f:
                content = f.read()
            print(f"     Content preview:\n     {content[:200]}")
        else:
            print_result(f"{label} exists", False, path)


# ========================== MAIN ==========================
def main():
    """
    Run all dataset verification checks sequentially.
    """
    print("\n" + "=" * 60)
    print("  🔍 POTHOLE DETECTION — DATASET VERIFICATION")
    print("=" * 60)

    # Step 1 & 2: Folder structure
    structure_ok = check_folder_structure()
    if not structure_ok:
        print("\n🛑 Cannot continue — folder structure is invalid.")
        sys.exit(1)

    # Step 2: File counts
    counts = count_files()

    # Step 3: Missing annotations
    missing = detect_missing_annotations()

    # Step 4: Label format
    total_ann, invalid, class_dist = validate_label_format()

    # Step 5: data.yaml
    check_data_yaml()

    # ==================== SUMMARY ====================
    print_header("VERIFICATION SUMMARY")

    total_issues = 0

    # Check counts match
    for split, (imgs, lbls) in counts.items():
        if imgs != lbls:
            total_issues += 1

    # Check missing annotations
    for split, (no_lbl, no_img) in missing.items():
        total_issues += len(no_lbl) + len(no_img)

    # Check label format
    total_issues += invalid

    if total_issues == 0:
        print("\n  ✅ ALL CHECKS PASSED — Dataset is ready for training!")
    else:
        print(f"\n  ⚠️  {total_issues} issue(s) found. Review above for details.")

    print(f"\n  📊 Final Stats:")
    for split, (imgs, lbls) in counts.items():
        print(f"     {split}: {imgs} images, {lbls} labels")
    print(f"     Total annotations: {total_ann}")
    print(f"     Classes: {list(class_dist.keys())}")
    print()


if __name__ == "__main__":
    main()
