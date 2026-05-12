"""
detect_webcam.py — Real-time Webcam Pothole Detection Module

Runs YOLOv8 inference on live webcam feed with real-time bounding boxes,
severity classification, and FPS display. Optionally records the session.

========================================================
TERMINAL COMMANDS:
    # Default webcam (camera 0)
    python detect_webcam.py

    # Specific camera index
    python detect_webcam.py --camera 1

    # With recording
    python detect_webcam.py --record

    # With custom model
    python detect_webcam.py --model models/best.pt --conf 0.3
========================================================

EXPECTED OUTPUT:
    ✅ Live webcam window with real-time detections
    ✅ Press 'q' to quit
    ✅ Press 's' to save a screenshot
    ✅ Recorded video saved to outputs/videos/ (if --record)

DEBUGGING:
    - Webcam not opening? Check camera index (try --camera 0 or 1)
    - Low FPS? Lower --imgsz or use a lighter model
    - Black screen? Check webcam permissions in system settings
"""

import os
import sys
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
OUTPUT_DIR_VIDEOS = os.path.join(ROOT_DIR, "outputs", "videos")
OUTPUT_DIR_IMAGES = os.path.join(ROOT_DIR, "outputs", "images")
DEFAULT_MODEL = os.path.join(ROOT_DIR, "models", "best.pt")
FALLBACK_MODEL = "yolov8n.pt"


# ========================== DRAWING ==========================
def draw_detection(img, x1, y1, x2, y2, confidence, severity, color):
    """Draw a styled bounding box with label."""
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    corner_len = min(15, (x2 - x1) // 4, (y2 - y1) // 4)
    thick = 3
    cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, thick)
    cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, thick)
    cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, thick)
    cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, thick)
    cv2.line(img, (x1, y2), (x1 + corner_len, y2), color, thick)
    cv2.line(img, (x1, y2), (x1, y2 - corner_len), color, thick)
    cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, thick)
    cv2.line(img, (x2, y2), (x2, y2 - corner_len), color, thick)

    label = f"{severity} {confidence:.0%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, 0.5, 1)
    label_y = max(y1 - 5, th + 10)
    cv2.rectangle(img, (x1, label_y - th - 6), (x1 + tw + 8, label_y + 2), color, -1)
    cv2.putText(img, label, (x1 + 4, label_y - 2), font, 0.5,
                (0, 0, 0), 1, cv2.LINE_AA)


def draw_webcam_overlay(img, count, avg_conf, severity_counts, fps, recording):
    """Draw a webcam-specific live HUD overlay."""
    h, w = img.shape[:2]
    overlay = img.copy()

    # Top bar
    cv2.rectangle(overlay, (0, 0), (w, 65), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    # Title
    title = "POTHOLE DETECTION — LIVE"
    cv2.putText(img, title, (15, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    # Recording indicator
    if recording:
        cv2.circle(img, (w - 20, 18), 8, (0, 0, 255), -1)
        cv2.putText(img, "REC", (w - 55, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)

    # Stats
    stats = f"Potholes: {count} | Conf: {avg_conf:.0%} | FPS: {fps:.1f}"
    cv2.putText(img, stats, (15, 43),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)

    # Severity indicators
    x_off = 15
    for sev, cnt in severity_counts.items():
        color = get_severity_color(sev)
        cv2.circle(img, (x_off + 6, 58), 5, color, -1)
        cv2.putText(img, f"{sev}: {cnt}", (x_off + 16, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (180, 180, 180), 1, cv2.LINE_AA)
        x_off += 95

    # Controls hint at bottom
    hint = "[Q] Quit | [S] Screenshot"
    cv2.putText(img, hint, (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1, cv2.LINE_AA)


# ========================== WEBCAM DETECTION ==========================
def detect_webcam(camera_index=0, model_path=None, conf_threshold=0.25,
                  record=False):
    """
    Run real-time pothole detection on webcam feed.

    Args:
        camera_index (int): Camera device index (default: 0).
        model_path (str, optional): Path to YOLO model weights.
        conf_threshold (float): Minimum confidence threshold.
        record (bool): Record the session to a video file.

    Returns:
        dict: Session summary.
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
        return None

    # Open webcam
    print(f"  Opening camera {camera_index}...")
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"  Error: Cannot open camera {camera_index}")
        print("  Troubleshooting:")
        print("    - Check if webcam is connected")
        print("    - Try a different --camera index (0, 1, 2)")
        print("    - Check webcam permissions in system settings")
        return None

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Camera opened: {frame_w}x{frame_h}")

    # Setup recording
    writer = None
    if record:
        os.makedirs(OUTPUT_DIR_VIDEOS, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(OUTPUT_DIR_VIDEOS, f"webcam_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, 20.0, (frame_w, frame_h))
        print(f"  Recording to: {output_path}")

    # Initialize logger
    det_logger = DetectionLogger()

    # Ensure screenshot directory exists
    os.makedirs(OUTPUT_DIR_IMAGES, exist_ok=True)

    # Main loop
    frame_count = 0
    total_detections = 0
    screenshot_count = 0
    start_time = time.time()

    print("\n  Live detection started. Press 'q' to quit, 's' for screenshot.")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("  Lost camera feed.")
                break

            frame_count += 1
            img_area = frame_h * frame_w

            # Inference
            frame_start = time.time()
            results = model(frame, conf=conf_threshold, verbose=False)
            frame_time = time.time() - frame_start
            fps = 1.0 / frame_time if frame_time > 0 else 0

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

                draw_detection(frame, x1, y1, x2, y2, conf, severity, color)

                detections.append({
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "confidence": conf,
                    "severity": severity,
                    "area_percentage": detail["percentage"],
                })
                severity_counts[severity] += 1
                confidences.append(conf)

            total_detections += len(detections)
            avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

            # Draw HUD
            draw_webcam_overlay(frame, len(detections), avg_conf,
                                severity_counts, fps, record)

            # Record frame
            if writer:
                writer.write(frame)

            # Log periodically (every 60 frames ~ 2 seconds at 30fps)
            if frame_count % 60 == 0 and detections:
                det_logger.log_detection(f"webcam_frame_{frame_count:06d}", detections)

            # Display
            cv2.imshow("Pothole Detection — Webcam", frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("\n  Quit by user.")
                break
            elif key == ord("s"):
                screenshot_count += 1
                ss_path = os.path.join(
                    OUTPUT_DIR_IMAGES,
                    f"webcam_screenshot_{screenshot_count}.jpg"
                )
                cv2.imwrite(ss_path, frame)
                print(f"  Screenshot saved: {ss_path}")

    except KeyboardInterrupt:
        print("\n  Interrupted by user.")

    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    # Save logs
    det_logger.save_summary()
    det_logger.print_summary()

    elapsed = time.time() - start_time
    print(f"\n  Session ended:")
    print(f"    Frames: {frame_count}")
    print(f"    Total detections: {total_detections}")
    print(f"    Screenshots: {screenshot_count}")
    print(f"    Duration: {elapsed:.1f}s")

    return {
        "frames": frame_count,
        "total_detections": total_detections,
        "screenshots": screenshot_count,
        "duration": elapsed,
    }


# ========================== MAIN ==========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pothole Detection — Webcam Mode")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera device index (default: 0)")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to YOLO model weights")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument("--record", action="store_true",
                        help="Record webcam session to video file")
    args = parser.parse_args()

    print("=" * 60)
    print("  POTHOLE DETECTION — WEBCAM MODE")
    print("=" * 60)

    detect_webcam(
        camera_index=args.camera,
        model_path=args.model,
        conf_threshold=args.conf,
        record=args.record,
    )
