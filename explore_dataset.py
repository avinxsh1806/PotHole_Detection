"""
explore_dataset.py — Dataset Exploration & Visualization Script

Explores the pothole detection dataset by analyzing image dimensions,
label statistics, bounding box size distribution, and generating
sample annotation visualizations.

========================================================
TERMINAL COMMAND:
    python explore_dataset.py
========================================================

EXPECTED OUTPUT:
    ✅ Image dimension statistics
    ✅ Bounding box size distribution
    ✅ Annotation density histogram
    ✅ Sample images with drawn bounding boxes saved to outputs/evaluation/

DEBUGGING:
    - If cv2 import fails: pip install opencv-python
    - If matplotlib import fails: pip install matplotlib
    - If no images found, verify dataset path in verify_dataset.py first
"""

import os
import sys
import glob
import random
import cv2
import numpy as np

# Try matplotlib — optional for histogram generation
try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend for saving plots
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("⚠️  matplotlib not installed. Histograms will be skipped.")
    print("   Install with: pip install matplotlib")


# ========================== CONFIG ==========================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(
    ROOT_DIR, "data", "dataset",
    "Pothole Detection.v10-v5-rotation-only.yolov8"
)
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs", "evaluation")
SPLITS = ["train", "valid", "test"]
NUM_SAMPLES = 6  # Number of sample images to visualize
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ========================== HELPERS ==========================
def print_header(title):
    """Print a formatted section header."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def parse_yolo_label(label_path):
    """
    Parse a YOLO format label file.

    Args:
        label_path (str): Path to the .txt label file.

    Returns:
        list: List of tuples (class_id, x_center, y_center, width, height).
    """
    annotations = []
    if not os.path.exists(label_path):
        return annotations

    with open(label_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 5:
                try:
                    cls_id = int(parts[0])
                    x_c = float(parts[1])
                    y_c = float(parts[2])
                    w = float(parts[3])
                    h = float(parts[4])
                    annotations.append((cls_id, x_c, y_c, w, h))
                except ValueError:
                    continue
    return annotations


# ========================== ANALYSIS ==========================
def analyze_image_dimensions():
    """
    Analyze image dimensions across all splits.

    Returns:
        dict: Statistics about image widths and heights.
    """
    print_header("IMAGE DIMENSION ANALYSIS")

    widths = []
    heights = []

    for split in SPLITS:
        images_dir = os.path.join(DATASET_DIR, split, "images")
        if not os.path.isdir(images_dir):
            continue

        for img_file in os.listdir(images_dir):
            ext = os.path.splitext(img_file)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            img_path = os.path.join(images_dir, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                h, w = img.shape[:2]
                widths.append(w)
                heights.append(h)

    if not widths:
        print("  ❌ No images found!")
        return {}

    stats = {
        "count": len(widths),
        "width_min": min(widths),
        "width_max": max(widths),
        "width_mean": np.mean(widths),
        "height_min": min(heights),
        "height_max": max(heights),
        "height_mean": np.mean(heights),
    }

    print(f"  📊 Total images analyzed: {stats['count']}")
    print(f"  📐 Width  — Min: {stats['width_min']}, Max: {stats['width_max']}, "
          f"Mean: {stats['width_mean']:.0f}")
    print(f"  📐 Height — Min: {stats['height_min']}, Max: {stats['height_max']}, "
          f"Mean: {stats['height_mean']:.0f}")

    # Unique dimensions
    unique_dims = set(zip(widths, heights))
    print(f"  📐 Unique dimensions: {len(unique_dims)}")
    if len(unique_dims) <= 5:
        for w, h in unique_dims:
            count = sum(1 for ww, hh in zip(widths, heights) if ww == w and hh == h)
            print(f"     {w}x{h}: {count} images")

    return stats


def analyze_bounding_boxes():
    """
    Analyze bounding box sizes, aspect ratios, and annotation density.

    Returns:
        dict: Statistics about bounding boxes.
    """
    print_header("BOUNDING BOX ANALYSIS")

    bbox_widths = []
    bbox_heights = []
    bbox_areas = []
    annotations_per_image = []

    for split in SPLITS:
        labels_dir = os.path.join(DATASET_DIR, split, "labels")
        if not os.path.isdir(labels_dir):
            continue

        for label_file in glob.glob(os.path.join(labels_dir, "*.txt")):
            annotations = parse_yolo_label(label_file)
            annotations_per_image.append(len(annotations))

            for cls_id, x_c, y_c, w, h in annotations:
                bbox_widths.append(w)
                bbox_heights.append(h)
                bbox_areas.append(w * h)

    if not bbox_areas:
        print("  ❌ No bounding boxes found!")
        return {}

    stats = {
        "total_boxes": len(bbox_areas),
        "area_min": min(bbox_areas),
        "area_max": max(bbox_areas),
        "area_mean": np.mean(bbox_areas),
        "area_median": np.median(bbox_areas),
        "width_mean": np.mean(bbox_widths),
        "height_mean": np.mean(bbox_heights),
        "avg_per_image": np.mean(annotations_per_image),
        "max_per_image": max(annotations_per_image),
    }

    print(f"  📊 Total bounding boxes: {stats['total_boxes']}")
    print(f"  📏 Area (normalized²) — Min: {stats['area_min']:.6f}, "
          f"Max: {stats['area_max']:.4f}, Mean: {stats['area_mean']:.6f}")
    print(f"  📏 Width (normalized) — Mean: {stats['width_mean']:.4f}")
    print(f"  📏 Height (normalized) — Mean: {stats['height_mean']:.4f}")
    print(f"  🔢 Annotations per image — Avg: {stats['avg_per_image']:.1f}, "
          f"Max: {stats['max_per_image']}")

    # Size categories (using normalized area)
    small = sum(1 for a in bbox_areas if a < 0.01)
    medium = sum(1 for a in bbox_areas if 0.01 <= a < 0.05)
    large = sum(1 for a in bbox_areas if a >= 0.05)
    print(f"\n  📊 Size Distribution:")
    print(f"     Small  (area < 1%):   {small} ({100*small/len(bbox_areas):.1f}%)")
    print(f"     Medium (1% - 5%):     {medium} ({100*medium/len(bbox_areas):.1f}%)")
    print(f"     Large  (area >= 5%):  {large} ({100*large/len(bbox_areas):.1f}%)")

    # Generate histograms if matplotlib is available
    if HAS_MATPLOTLIB:
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        # Bounding box area distribution
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        axes[0].hist(bbox_areas, bins=50, color="#4CAF50", edgecolor="black", alpha=0.8)
        axes[0].set_title("BBox Area Distribution")
        axes[0].set_xlabel("Normalized Area")
        axes[0].set_ylabel("Count")

        axes[1].hist(annotations_per_image, bins=range(0, max(annotations_per_image)+2),
                     color="#2196F3", edgecolor="black", alpha=0.8)
        axes[1].set_title("Annotations per Image")
        axes[1].set_xlabel("Number of BBoxes")
        axes[1].set_ylabel("Count")

        axes[2].scatter(bbox_widths, bbox_heights, alpha=0.3, s=10, color="#FF5722")
        axes[2].set_title("BBox Width vs Height")
        axes[2].set_xlabel("Width (normalized)")
        axes[2].set_ylabel("Height (normalized)")

        plt.tight_layout()
        hist_path = os.path.join(OUTPUT_DIR, "dataset_statistics.png")
        plt.savefig(hist_path, dpi=150)
        plt.close()
        print(f"\n  📈 Histograms saved to: {hist_path}")

    return stats


def visualize_samples():
    """
    Draw bounding boxes on random sample images and save them.

    Saves annotated sample images to outputs/evaluation/.
    """
    print_header("SAMPLE ANNOTATION VISUALIZATION")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Collect all image paths with labels
    all_images = []
    for split in SPLITS:
        images_dir = os.path.join(DATASET_DIR, split, "images")
        labels_dir = os.path.join(DATASET_DIR, split, "labels")
        if not os.path.isdir(images_dir):
            continue

        for img_file in os.listdir(images_dir):
            ext = os.path.splitext(img_file)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            basename = os.path.splitext(img_file)[0]
            label_path = os.path.join(labels_dir, basename + ".txt")
            if os.path.exists(label_path):
                all_images.append((
                    os.path.join(images_dir, img_file),
                    label_path,
                    split
                ))

    if not all_images:
        print("  ❌ No annotated images found!")
        return

    # Pick random samples
    samples = random.sample(all_images, min(NUM_SAMPLES, len(all_images)))

    for idx, (img_path, label_path, split) in enumerate(samples):
        img = cv2.imread(img_path)
        if img is None:
            print(f"  ⚠️  Could not read: {img_path}")
            continue

        h, w = img.shape[:2]
        annotations = parse_yolo_label(label_path)

        # Draw bounding boxes
        for cls_id, x_c, y_c, bw, bh in annotations:
            # Convert YOLO normalized coords to pixel coords
            x1 = int((x_c - bw / 2) * w)
            y1 = int((y_c - bh / 2) * h)
            x2 = int((x_c + bw / 2) * w)
            y2 = int((y_c + bh / 2) * h)

            # Color based on relative area
            area_pct = (bw * bh) * 100
            if area_pct < 1.5:
                color = (0, 255, 0)   # Green — Small
                severity = "Small"
            elif area_pct < 4.0:
                color = (0, 255, 255) # Yellow — Medium
                severity = "Medium"
            else:
                color = (0, 0, 255)   # Red — Large
                severity = "Large"

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"pothole ({severity})"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
            cv2.putText(img, label, (x1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        # Add info overlay
        info = f"[{split.upper()}] {len(annotations)} annotations"
        cv2.putText(img, info, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        # Save
        save_path = os.path.join(OUTPUT_DIR, f"sample_{idx+1}_{split}.jpg")
        cv2.imwrite(save_path, img)
        print(f"  📸 Sample {idx+1}: {os.path.basename(img_path)} — "
              f"{len(annotations)} annotations → {save_path}")

    print(f"\n  ✅ {len(samples)} sample visualizations saved to {OUTPUT_DIR}")


# ========================== MAIN ==========================
def main():
    """Run all dataset exploration steps."""
    print("\n" + "=" * 60)
    print("  🔎 POTHOLE DETECTION — DATASET EXPLORATION")
    print("=" * 60)

    # Check dataset exists
    if not os.path.isdir(DATASET_DIR):
        print(f"\n  ❌ Dataset not found at: {DATASET_DIR}")
        print("     Run verify_dataset.py first!")
        sys.exit(1)

    # Run analyses
    dim_stats = analyze_image_dimensions()
    bbox_stats = analyze_bounding_boxes()
    visualize_samples()

    print_header("EXPLORATION COMPLETE")
    print("  ✅ All analyses finished.")
    print(f"  📁 Results saved to: {OUTPUT_DIR}")
    print()


if __name__ == "__main__":
    main()
