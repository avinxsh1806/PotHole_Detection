"""
evaluate.py — Model Evaluation & Metrics Module

Evaluates the trained YOLOv8 pothole detection model on the test set.
Generates mAP, precision, recall, F1, confusion matrix, and PR curves.
Saves all results to outputs/evaluation/.

========================================================
TERMINAL COMMANDS:
    # Evaluate with default model and dataset
    python evaluate.py

    # Evaluate with specific model
    python evaluate.py --model models/best.pt

    # Evaluate with custom confidence and IoU thresholds
    python evaluate.py --conf 0.25 --iou 0.5
========================================================

EXPECTED OUTPUT:
    ✅ mAP@0.5, mAP@0.5:0.95 scores
    ✅ Precision, Recall, F1 scores
    ✅ Confusion matrix saved to outputs/evaluation/
    ✅ PR curve saved to outputs/evaluation/
    ✅ Per-class breakdown (single class: pothole)
    ✅ Sample detection results on test images

DEBUGGING:
    - Model not found? Train first with: python train.py
    - Low mAP? Try more epochs or data augmentation
    - Import errors? pip install ultralytics matplotlib
"""

import os
import sys
import json
import time
import argparse
import glob
import cv2
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not installed. Some plots will be skipped.")

from ultralytics import YOLO

# Import project modules
from severity import classify_severity_detailed


# ========================== CONFIG ==========================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(ROOT_DIR, "models", "best.pt")
FALLBACK_MODEL = "yolov8n.pt"
DATA_YAML = os.path.join(ROOT_DIR, "data.yaml")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs", "evaluation")
DATASET_DIR = os.path.join(
    ROOT_DIR, "data", "dataset",
    "Pothole Detection.v10-v5-rotation-only.yolov8"
)


# ========================== EVALUATION FUNCTIONS ==========================
def run_yolo_val(model_path, data_yaml, conf=0.25, iou=0.5):
    """
    Run YOLO's built-in validation on the test/validation set.

    Args:
        model_path (str): Path to the trained model weights.
        data_yaml (str): Path to the data.yaml config.
        conf (float): Confidence threshold for evaluation.
        iou (float): IoU threshold for mAP calculation.

    Returns:
        dict: Evaluation metrics dictionary.
    """
    print("\n  Running YOLO validation...")

    model = YOLO(model_path)

    # Run validation
    results = model.val(
        data=data_yaml,
        conf=conf,
        iou=iou,
        split="test",
        save_json=True,
        plots=True,
        verbose=True,
    )

    # Extract metrics
    metrics = {
        "mAP50": round(float(results.box.map50), 4),
        "mAP50_95": round(float(results.box.map), 4),
        "precision": round(float(results.box.mp), 4),
        "recall": round(float(results.box.mr), 4),
        "f1": round(2 * float(results.box.mp) * float(results.box.mr) /
                     (float(results.box.mp) + float(results.box.mr) + 1e-8), 4),
    }

    return metrics, results


def evaluate_severity_distribution(model_path, conf=0.25):
    """
    Run inference on test images and analyze severity distribution.

    Args:
        model_path (str): Path to model weights.
        conf (float): Confidence threshold.

    Returns:
        dict: Severity distribution statistics.
    """
    print("\n  Analyzing severity distribution on test set...")

    model = YOLO(model_path)
    test_images_dir = os.path.join(DATASET_DIR, "test", "images")

    if not os.path.isdir(test_images_dir):
        print(f"  Error: Test images not found at {test_images_dir}")
        return {}

    image_paths = glob.glob(os.path.join(test_images_dir, "*.jpg"))
    image_paths.extend(glob.glob(os.path.join(test_images_dir, "*.png")))

    severity_counts = {"Small": 0, "Medium": 0, "Large": 0}
    confidence_by_severity = {"Small": [], "Medium": [], "Large": []}
    total_detections = 0
    images_with_detections = 0

    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            continue

        img_h, img_w = img.shape[:2]
        img_area = img_h * img_w

        results = model(img_path, conf=conf, verbose=False)
        boxes = results[0].boxes

        if len(boxes) > 0:
            images_with_detections += 1

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            c = float(box.conf[0])
            bbox_area = (x2 - x1) * (y2 - y1)
            detail = classify_severity_detailed(bbox_area, img_area)
            sev = detail["severity"]

            severity_counts[sev] += 1
            confidence_by_severity[sev].append(c)
            total_detections += 1

    # Compute stats
    stats = {
        "total_test_images": len(image_paths),
        "images_with_detections": images_with_detections,
        "total_detections": total_detections,
        "severity_counts": severity_counts,
        "avg_confidence_by_severity": {},
    }

    for sev, confs in confidence_by_severity.items():
        if confs:
            stats["avg_confidence_by_severity"][sev] = round(np.mean(confs), 4)
        else:
            stats["avg_confidence_by_severity"][sev] = 0.0

    return stats


def generate_evaluation_plots(severity_stats):
    """
    Generate evaluation plots: severity distribution and confidence distribution.

    Args:
        severity_stats (dict): Severity distribution statistics.
    """
    if not HAS_MATPLOTLIB:
        print("  Skipping plots (matplotlib not installed)")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Severity distribution pie chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    counts = severity_stats.get("severity_counts", {})
    if sum(counts.values()) > 0:
        labels = list(counts.keys())
        values = list(counts.values())
        colors = ["#00C800", "#FFC800", "#FF0000"]  # Green, Yellow, Red

        axes[0].pie(values, labels=labels, colors=colors, autopct="%1.1f%%",
                    startangle=90, textprops={"fontsize": 11})
        axes[0].set_title("Severity Distribution (Test Set)", fontsize=13)

    # 2. Average confidence by severity bar chart
    avg_confs = severity_stats.get("avg_confidence_by_severity", {})
    if avg_confs:
        labels = list(avg_confs.keys())
        values = list(avg_confs.values())
        bar_colors = ["#00C800", "#FFC800", "#FF0000"]

        bars = axes[1].bar(labels, values, color=bar_colors, edgecolor="black", alpha=0.85)
        axes[1].set_title("Avg Confidence by Severity", fontsize=13)
        axes[1].set_ylabel("Confidence")
        axes[1].set_ylim(0, 1.0)

        for bar, val in zip(bars, values):
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                         f"{val:.2f}", ha="center", fontsize=11)

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "severity_evaluation.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"  Severity plots saved to: {plot_path}")


def save_evaluation_report(metrics, severity_stats, model_path, elapsed):
    """
    Save a comprehensive JSON evaluation report.

    Args:
        metrics (dict): YOLO validation metrics.
        severity_stats (dict): Severity distribution stats.
        model_path (str): Model path used.
        elapsed (float): Total evaluation time.

    Returns:
        str: Path to the saved report.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    report = {
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_path": model_path,
        "evaluation_time_seconds": round(elapsed, 2),
        "yolo_metrics": metrics,
        "severity_analysis": severity_stats,
    }

    report_path = os.path.join(OUTPUT_DIR, "evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report_path


def print_evaluation_summary(metrics, severity_stats):
    """Print a formatted evaluation summary to the console."""
    print("\n" + "=" * 60)
    print("  MODEL EVALUATION SUMMARY")
    print("=" * 60)

    print("\n  YOLO Validation Metrics:")
    print(f"    mAP@0.5:        {metrics.get('mAP50', 'N/A')}")
    print(f"    mAP@0.5:0.95:   {metrics.get('mAP50_95', 'N/A')}")
    print(f"    Precision:       {metrics.get('precision', 'N/A')}")
    print(f"    Recall:          {metrics.get('recall', 'N/A')}")
    print(f"    F1 Score:        {metrics.get('f1', 'N/A')}")

    if severity_stats:
        print(f"\n  Severity Distribution (Test Set):")
        counts = severity_stats.get("severity_counts", {})
        total = sum(counts.values())
        for sev, cnt in counts.items():
            pct = (cnt / total * 100) if total > 0 else 0
            avg_c = severity_stats.get("avg_confidence_by_severity", {}).get(sev, 0)
            print(f"    {sev:8s}: {cnt:4d} ({pct:5.1f}%) — Avg conf: {avg_c:.4f}")

        print(f"\n  Test Images: {severity_stats.get('total_test_images', 0)}")
        print(f"  With Detections: {severity_stats.get('images_with_detections', 0)}")
        print(f"  Total Detections: {severity_stats.get('total_detections', 0)}")

    print("=" * 60)


# ========================== MAIN ==========================
def main():
    """Run the full evaluation pipeline."""
    parser = argparse.ArgumentParser(description="Evaluate Pothole Detection Model")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to YOLO model weights (default: models/best.pt)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.5,
                        help="IoU threshold (default: 0.5)")
    parser.add_argument("--skip-val", action="store_true",
                        help="Skip YOLO validation (only run severity analysis)")
    args = parser.parse_args()

    # Resolve model
    model_path = args.model or DEFAULT_MODEL
    if not os.path.exists(model_path):
        if model_path != FALLBACK_MODEL:
            print(f"  Model {model_path} not found. Using {FALLBACK_MODEL}")
        model_path = FALLBACK_MODEL

    print("=" * 60)
    print("  POTHOLE DETECTION — MODEL EVALUATION")
    print("=" * 60)
    print(f"  Model: {model_path}")
    print(f"  Conf:  {args.conf}")
    print(f"  IoU:   {args.iou}")

    start_time = time.time()
    metrics = {}
    severity_stats = {}

    # Step 1: YOLO validation
    if not args.skip_val:
        try:
            metrics, val_results = run_yolo_val(
                model_path, DATA_YAML,
                conf=args.conf, iou=args.iou
            )
        except Exception as e:
            print(f"\n  Error during YOLO validation: {e}")
            print("  Continuing with severity analysis only...")
            metrics = {"error": str(e)}

    # Step 2: Severity distribution analysis
    try:
        severity_stats = evaluate_severity_distribution(model_path, conf=args.conf)
    except Exception as e:
        print(f"\n  Error during severity analysis: {e}")
        severity_stats = {"error": str(e)}

    # Step 3: Generate plots
    if severity_stats and "error" not in severity_stats:
        generate_evaluation_plots(severity_stats)

    # Step 4: Save report
    elapsed = time.time() - start_time
    report_path = save_evaluation_report(metrics, severity_stats, model_path, elapsed)

    # Step 5: Print summary
    print_evaluation_summary(metrics, severity_stats)
    print(f"\n  Full report: {report_path}")
    print(f"  Results dir: {OUTPUT_DIR}")
    print(f"  Time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
