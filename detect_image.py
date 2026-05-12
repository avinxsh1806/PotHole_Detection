"""
detect_image.py — Image-based Pothole Detection Module

Runs YOLOv8 inference on images, draws bounding boxes with severity
classification, confidence scores, and count overlay. Saves annotated
results to outputs/images/ and logs to outputs/logs/.

========================================================
TERMINAL COMMANDS:
    # Detect on a single image
    python detect_image.py --source "data/dataset/Pothole Detection.v10-v5-rotation-only.yolov8/test/images/021_png.rf.10df3c2d0c2021c7dd7f90830d1c8ed6.jpg"

    # Detect on all images in a directory
    python detect_image.py --source "data/dataset/Pothole Detection.v10-v5-rotation-only.yolov8/test/images"

    # Use custom model and confidence threshold
    python detect_image.py --source <path> --model models/best.pt --conf 0.3
========================================================

EXPECTED OUTPUT:
    ✅ Annotated images saved to outputs/images/
    ✅ Console summary with detection count per image
    ✅ CSV/JSON logs saved to outputs/logs/

DEBUGGING:
    - No detections? Lower --conf threshold (try 0.15)
    - Wrong detections? Use trained best.pt instead of yolov8n.pt
    - FileNotFoundError? Check --source path exists
"""

import os
import sys
import glob
import argparse
import time
import cv2
import numpy as np
from ultralytics import YOLO

# Import project modules
from severity import classify_severity, get_severity_color, classify_severity_detailed
from logger import DetectionLogger


# ========================== CONFIG ==========================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs", "images")
DEFAULT_MODEL = os.path.join(ROOT_DIR, "models", "best.pt")
FALLBACK_MODEL = "yolov8n.pt"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# ========================== DRAWING FUNCTIONS ==========================
def draw_detection(img, x1, y1, x2, y2, confidence, severity, color):
    """
    Draw a styled bounding box with label on the image.

    Args:
        img (np.ndarray): Image to draw on (modified in-place).
        x1, y1, x2, y2 (int): Bounding box coordinates.
        confidence (float): Detection confidence (0-1).
        severity (str): Severity level string.
        color (tuple): BGR color for the box.
    """
    # Draw main bounding box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    # Draw corner accents for premium look
    corner_len = min(20, (x2 - x1) // 4, (y2 - y1) // 4)
    thick = 3
    # Top-left
    cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, thick)
    cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, thick)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, thick)
    cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, thick)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + corner_len, y2), color, thick)
    cv2.line(img, (x1, y2), (x1, y2 - corner_len), color, thick)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, thick)
    cv2.line(img, (x2, y2), (x2, y2 - corner_len), color, thick)

    # Label text
    label = f"{severity} {confidence:.0%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)

    # Label background
    label_y = max(y1 - 5, th + 10)
    cv2.rectangle(img, (x1, label_y - th - 6), (x1 + tw + 8, label_y + 2), color, -1)
    cv2.putText(img, label, (x1 + 4, label_y - 2), font, font_scale,
                (0, 0, 0), 1, cv2.LINE_AA)


def draw_summary_overlay(img, count, avg_conf, severity_counts, inference_time):
    """
    Draw a summary dashboard overlay on the image.

    Args:
        img (np.ndarray): Image to draw on (modified in-place).
        count (int): Total pothole count.
        avg_conf (float): Average confidence score.
        severity_counts (dict): Count per severity level.
        inference_time (float): Inference time in seconds.
    """
    h, w = img.shape[:2]
    overlay = img.copy()

    # Semi-transparent dark bar at top
    bar_height = 70
    cv2.rectangle(overlay, (0, 0), (w, bar_height), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    # Title
    cv2.putText(img, "POTHOLE DETECTION SYSTEM", (15, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    # Stats line
    stats = f"Potholes: {count} | Avg Conf: {avg_conf:.0%} | Time: {inference_time:.2f}s"
    cv2.putText(img, stats, (15, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    # Severity breakdown with colored indicators
    x_offset = 15
    y_pos = 63
    for sev, cnt in severity_counts.items():
        color = get_severity_color(sev)
        cv2.circle(img, (x_offset + 6, y_pos - 4), 5, color, -1)
        label = f"{sev}: {cnt}"
        cv2.putText(img, label, (x_offset + 16, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1, cv2.LINE_AA)
        x_offset += 100

    # Timestamp
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(img, timestamp, (w - 170, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1, cv2.LINE_AA)


# ========================== DETECTION PIPELINE ==========================
def detect_image(source_path, model_path=None, conf_threshold=0.25, save=True):
    """
    Run pothole detection on one or more images.

    Args:
        source_path (str): Path to an image file or directory of images.
        model_path (str, optional): Path to YOLO model weights.
        conf_threshold (float): Minimum confidence threshold.
        save (bool): Whether to save annotated images and logs.

    Returns:
        list: List of per-image detection summaries.
    """
    # Resolve model
    if model_path is None:
        model_path = DEFAULT_MODEL

    if not os.path.exists(model_path):
        if model_path != FALLBACK_MODEL:
            print(f"  Model {model_path} not found. Using {FALLBACK_MODEL}")
        model_path = FALLBACK_MODEL

    # Load model
    print(f"\n  Loading model: {model_path}")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"  Error loading model: {e}")
        return []

    # Collect image paths
    if os.path.isdir(source_path):
        image_paths = []
        for ext in SUPPORTED_EXTENSIONS:
            image_paths.extend(glob.glob(os.path.join(source_path, f"*{ext}")))
        image_paths.sort()
    elif os.path.isfile(source_path):
        image_paths = [source_path]
    else:
        print(f"  Error: Source not found — {source_path}")
        return []

    if not image_paths:
        print(f"  No images found at: {source_path}")
        return []

    print(f"  Found {len(image_paths)} image(s) to process.")

    # Initialize logger
    det_logger = DetectionLogger() if save else None

    # Ensure output directory exists
    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Process each image
    all_summaries = []

    for img_idx, img_path in enumerate(image_paths):
        img = cv2.imread(img_path)
        if img is None:
            print(f"  [SKIP] Could not read: {img_path}")
            continue

        img_h, img_w = img.shape[:2]
        img_area = img_h * img_w
        img_name = os.path.basename(img_path)

        # Run inference
        start_time = time.time()
        results = model(img_path, conf=conf_threshold, verbose=False)
        inference_time = time.time() - start_time

        # Process detections
        detections = []
        severity_counts = {"Small": 0, "Medium": 0, "Large": 0}
        confidences = []

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])

            bbox_area = (x2 - x1) * (y2 - y1)
            detail = classify_severity_detailed(bbox_area, img_area)
            severity = detail["severity"]
            color = detail["color_bgr"]

            # Draw on image
            draw_detection(img, x1, y1, x2, y2, conf, severity, color)

            # Record detection
            detections.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "confidence": conf,
                "severity": severity,
                "area_percentage": detail["percentage"],
            })

            severity_counts[severity] += 1
            confidences.append(conf)

        # Draw summary overlay
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        draw_summary_overlay(img, len(detections), avg_conf,
                             severity_counts, inference_time)

        # Save annotated image
        if save:
            output_path = os.path.join(OUTPUT_DIR, f"detected_{img_name}")
            cv2.imwrite(output_path, img)

        # Log detections
        if det_logger:
            summary = det_logger.log_detection(img_name, detections)
            all_summaries.append(summary)

        # Console output
        print(f"  [{img_idx+1}/{len(image_paths)}] {img_name} -> "
              f"{len(detections)} potholes "
              f"(S:{severity_counts['Small']} M:{severity_counts['Medium']} "
              f"L:{severity_counts['Large']}) "
              f"[{inference_time:.2f}s]")

    # Save session logs
    if det_logger:
        det_logger.save_summary()
        det_logger.print_summary()

    return all_summaries


# ========================== MAIN ==========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pothole Detection on Images")
    parser.add_argument("--source", type=str, required=True,
                        help="Path to image file or directory")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to YOLO model weights (default: models/best.pt)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument("--no-save", action="store_true",
                        help="Do not save output images or logs")
    args = parser.parse_args()

    print("=" * 60)
    print("  POTHOLE DETECTION — IMAGE MODE")
    print("=" * 60)

    results = detect_image(
        source_path=args.source,
        model_path=args.model,
        conf_threshold=args.conf,
        save=not args.no_save,
    )

    if results:
        print(f"\n  Done! Processed {len(results)} images.")
        print(f"  Outputs: {OUTPUT_DIR}")
    else:
        print("\n  No results produced. Check source path and model.")
