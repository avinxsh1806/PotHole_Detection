"""
detect_video.py — Video-based Pothole Detection Module

Runs YOLOv8 inference on video files frame-by-frame, draws bounding
boxes with severity classification, and saves annotated output video.
Logs all detections to CSV/JSON.

========================================================
TERMINAL COMMANDS:
    # Detect on a video file
    python detect_video.py --source data/videos/sample.mp4

    # With custom model and confidence
    python detect_video.py --source video.mp4 --model models/best.pt --conf 0.3

    # Show live preview while processing
    python detect_video.py --source video.mp4 --show
========================================================

EXPECTED OUTPUT:
    ✅ Annotated video saved to outputs/videos/
    ✅ Per-frame detection overlay
    ✅ CSV/JSON logs saved to outputs/logs/

DEBUGGING:
    - Video not opening? Check codec support (install ffmpeg)
    - Slow processing? Use lower --imgsz (try 416)
    - No detections? Lower --conf threshold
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
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs", "videos")
DEFAULT_MODEL = os.path.join(ROOT_DIR, "models", "best.pt")
FALLBACK_MODEL = "yolov8n.pt"


# ========================== DRAWING (reused from detect_image) ===========
def draw_detection(img, x1, y1, x2, y2, confidence, severity, color):
    """Draw a styled bounding box with label on the image."""
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    # Corner accents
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

    # Label
    label = f"{severity} {confidence:.0%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, 0.5, 1)
    label_y = max(y1 - 5, th + 10)
    cv2.rectangle(img, (x1, label_y - th - 6), (x1 + tw + 8, label_y + 2), color, -1)
    cv2.putText(img, label, (x1 + 4, label_y - 2), font, 0.5,
                (0, 0, 0), 1, cv2.LINE_AA)


def draw_video_overlay(img, frame_num, total_frames, count, avg_conf,
                       severity_counts, fps_actual):
    """Draw a video-specific HUD overlay."""
    h, w = img.shape[:2]
    overlay = img.copy()

    # Top bar
    cv2.rectangle(overlay, (0, 0), (w, 65), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    # Title + frame counter
    progress = f"Frame {frame_num}/{total_frames}" if total_frames > 0 else f"Frame {frame_num}"
    cv2.putText(img, "POTHOLE DETECTION — VIDEO", (15, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, progress, (w - 180, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)

    # Stats
    stats = f"Potholes: {count} | Conf: {avg_conf:.0%} | FPS: {fps_actual:.1f}"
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


# ========================== VIDEO DETECTION PIPELINE ==========================
def detect_video(source_path, model_path=None, conf_threshold=0.25,
                 show=False, save=True):
    """
    Run pothole detection on a video file.

    Args:
        source_path (str): Path to the video file.
        model_path (str, optional): Path to YOLO model weights.
        conf_threshold (float): Minimum confidence threshold.
        show (bool): Show live preview window.
        save (bool): Save annotated video and logs.

    Returns:
        dict: Session summary with detection statistics.
    """
    # Validate source
    if not os.path.exists(source_path):
        print(f"  Error: Video not found — {source_path}")
        return None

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

    # Open video
    cap = cv2.VideoCapture(source_path)
    if not cap.isOpened():
        print(f"  Error: Cannot open video — {source_path}")
        return None

    # Video properties
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_name = os.path.basename(source_path)

    print(f"  Video: {video_name}")
    print(f"  Resolution: {frame_w}x{frame_h}")
    print(f"  FPS: {fps:.1f}")
    print(f"  Total frames: {total_frames}")

    # Setup output video writer
    writer = None
    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        output_name = f"detected_{os.path.splitext(video_name)[0]}.mp4"
        output_path = os.path.join(OUTPUT_DIR, output_name)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))

    # Initialize logger
    det_logger = DetectionLogger() if save else None

    # Process frames
    frame_num = 0
    total_detections = 0
    start_time = time.time()

    print(f"\n  Processing video...")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_num += 1
            img_area = frame_h * frame_w

            # Run inference
            frame_start = time.time()
            results = model(frame, conf=conf_threshold, verbose=False)
            frame_time = time.time() - frame_start
            fps_actual = 1.0 / frame_time if frame_time > 0 else 0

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

            # Draw HUD overlay
            avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
            draw_video_overlay(frame, frame_num, total_frames,
                               len(detections), avg_conf, severity_counts, fps_actual)

            total_detections += len(detections)

            # Write output frame
            if writer:
                writer.write(frame)

            # Log (every 30th frame to avoid huge logs)
            if det_logger and frame_num % 30 == 0 and detections:
                det_logger.log_detection(f"frame_{frame_num:06d}", detections)

            # Show preview
            if show:
                cv2.imshow("Pothole Detection — Video", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\n  Stopped by user (q pressed)")
                    break

            # Progress update every 100 frames
            if frame_num % 100 == 0:
                elapsed = time.time() - start_time
                eta = (elapsed / frame_num) * (total_frames - frame_num) if total_frames > 0 else 0
                print(f"    Frame {frame_num}/{total_frames} — "
                      f"{fps_actual:.1f} FPS — "
                      f"ETA: {eta:.0f}s")

    except KeyboardInterrupt:
        print("\n  Interrupted by user.")

    finally:
        cap.release()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    # Save logs
    if det_logger:
        det_logger.save_summary()
        det_logger.print_summary()

    elapsed_total = time.time() - start_time
    print(f"\n  Processing complete:")
    print(f"    Frames: {frame_num}")
    print(f"    Total detections: {total_detections}")
    print(f"    Time: {elapsed_total:.1f}s")
    if save and writer:
        print(f"    Output: {output_path}")

    return {
        "frames_processed": frame_num,
        "total_detections": total_detections,
        "processing_time": elapsed_total,
    }


# ========================== MAIN ==========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pothole Detection on Video")
    parser.add_argument("--source", type=str, required=True,
                        help="Path to video file")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to YOLO model weights")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument("--show", action="store_true",
                        help="Show live preview window")
    parser.add_argument("--no-save", action="store_true",
                        help="Do not save output video or logs")
    args = parser.parse_args()

    print("=" * 60)
    print("  POTHOLE DETECTION — VIDEO MODE")
    print("=" * 60)

    detect_video(
        source_path=args.source,
        model_path=args.model,
        conf_threshold=args.conf,
        show=args.show,
        save=not args.no_save,
    )
