"""
logger.py — Detection Logging Module

Logs pothole detection results to CSV and JSON files for analysis,
reporting, and audit trails. Used by detect_image.py, detect_video.py,
and detect_webcam.py.

========================================================
TERMINAL COMMAND (standalone test):
    python logger.py
========================================================

EXPECTED OUTPUT:
    ✅ CSV log file created at outputs/logs/
    ✅ JSON summary created at outputs/logs/
    ✅ Console summary printed

USAGE IN OTHER MODULES:
    from logger import DetectionLogger
    
    logger = DetectionLogger()
    logger.log_detection(image_name, detections)
    logger.save_summary()
========================================================

DEBUGGING:
    - If permission error: Check if outputs/logs/ directory exists
    - If CSV is empty: Ensure log_detection() is called before save
"""

import os
import csv
import json
import time
from datetime import datetime


# ========================== CONFIG ==========================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(ROOT_DIR, "outputs", "logs")


# ========================== DETECTION LOGGER ==========================
class DetectionLogger:
    """
    Logs pothole detection results to CSV and JSON files.

    Attributes:
        log_dir (str): Directory to save log files.
        session_id (str): Unique session identifier based on timestamp.
        csv_path (str): Path to the CSV log file.
        json_path (str): Path to the JSON summary file.
        detections (list): List of all logged detections.
        image_summaries (list): List of per-image summaries.
    """

    def __init__(self, log_dir=None):
        """
        Initialize the logger with a unique session ID.

        Args:
            log_dir (str, optional): Custom log directory. Defaults to outputs/logs/.
        """
        self.log_dir = log_dir or LOG_DIR
        os.makedirs(self.log_dir, exist_ok=True)

        # Create session-specific filenames
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(self.log_dir, f"detections_{self.session_id}.csv")
        self.json_path = os.path.join(self.log_dir, f"summary_{self.session_id}.json")

        # Internal storage
        self.detections = []
        self.image_summaries = []
        self.start_time = time.time()

        # Initialize CSV file with headers
        self._init_csv()

    def _init_csv(self):
        """Create the CSV file with headers."""
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "source_file",
                "detection_id",
                "x1", "y1", "x2", "y2",
                "confidence",
                "severity",
                "area_percentage",
                "bbox_width",
                "bbox_height",
            ])

    def log_detection(self, source_name, detections_list):
        """
        Log detections for a single image/frame.

        Args:
            source_name (str): Name of the source image or video frame.
            detections_list (list): List of detection dicts, each containing:
                - x1, y1, x2, y2 (int): Bounding box coordinates
                - confidence (float): Detection confidence score
                - severity (str): "Small", "Medium", or "Large"
                - area_percentage (float): BBox area as % of image area

        Returns:
            dict: Summary of detections for this image.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Count by severity
        severity_counts = {"Small": 0, "Medium": 0, "Large": 0}
        confidences = []

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            for idx, det in enumerate(detections_list):
                detection_id = f"{source_name}_{idx+1}"

                row = [
                    timestamp,
                    source_name,
                    detection_id,
                    det.get("x1", 0),
                    det.get("y1", 0),
                    det.get("x2", 0),
                    det.get("y2", 0),
                    round(det.get("confidence", 0.0), 4),
                    det.get("severity", "Unknown"),
                    round(det.get("area_percentage", 0.0), 4),
                    det.get("x2", 0) - det.get("x1", 0),  # bbox_width
                    det.get("y2", 0) - det.get("y1", 0),  # bbox_height
                ]
                writer.writerow(row)

                self.detections.append(row)
                severity = det.get("severity", "Unknown")
                if severity in severity_counts:
                    severity_counts[severity] += 1
                confidences.append(det.get("confidence", 0.0))

        # Create image summary
        summary = {
            "source": source_name,
            "timestamp": timestamp,
            "total_potholes": len(detections_list),
            "severity_breakdown": severity_counts,
            "avg_confidence": round(sum(confidences) / len(confidences), 4) if confidences else 0.0,
            "max_confidence": round(max(confidences), 4) if confidences else 0.0,
            "min_confidence": round(min(confidences), 4) if confidences else 0.0,
        }
        self.image_summaries.append(summary)

        return summary

    def save_summary(self):
        """
        Save a JSON summary of the entire detection session.

        Returns:
            str: Path to the saved JSON summary file.
        """
        elapsed = time.time() - self.start_time

        # Aggregate stats
        total_detections = sum(s["total_potholes"] for s in self.image_summaries)
        total_small = sum(s["severity_breakdown"]["Small"] for s in self.image_summaries)
        total_medium = sum(s["severity_breakdown"]["Medium"] for s in self.image_summaries)
        total_large = sum(s["severity_breakdown"]["Large"] for s in self.image_summaries)

        all_confidences = []
        for s in self.image_summaries:
            if s["total_potholes"] > 0:
                all_confidences.append(s["avg_confidence"])

        session_summary = {
            "session_id": self.session_id,
            "session_duration_seconds": round(elapsed, 2),
            "total_images_processed": len(self.image_summaries),
            "total_detections": total_detections,
            "severity_summary": {
                "Small": total_small,
                "Medium": total_medium,
                "Large": total_large,
            },
            "overall_avg_confidence": round(
                sum(all_confidences) / len(all_confidences), 4
            ) if all_confidences else 0.0,
            "csv_log_path": self.csv_path,
            "per_image_results": self.image_summaries,
        }

        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(session_summary, f, indent=2, ensure_ascii=False)

        return self.json_path

    def print_summary(self):
        """Print a formatted summary to the console."""
        elapsed = time.time() - self.start_time
        total = sum(s["total_potholes"] for s in self.image_summaries)
        total_small = sum(s["severity_breakdown"]["Small"] for s in self.image_summaries)
        total_medium = sum(s["severity_breakdown"]["Medium"] for s in self.image_summaries)
        total_large = sum(s["severity_breakdown"]["Large"] for s in self.image_summaries)

        print("\n" + "=" * 60)
        print("  DETECTION SESSION SUMMARY")
        print("=" * 60)
        print(f"  Session ID:       {self.session_id}")
        print(f"  Duration:         {elapsed:.1f}s")
        print(f"  Images processed: {len(self.image_summaries)}")
        print(f"  Total detections: {total}")
        print(f"  Severity breakdown:")
        print(f"    Small:  {total_small}")
        print(f"    Medium: {total_medium}")
        print(f"    Large:  {total_large}")
        print(f"  CSV log:  {self.csv_path}")
        print(f"  JSON log: {self.json_path}")
        print("=" * 60)


# ========================== SELF-TEST ==========================
def _run_tests():
    """Run self-tests for the logging module."""
    print("=" * 60)
    print("  LOGGER MODULE — SELF-TEST")
    print("=" * 60)

    # Create a test logger
    test_log_dir = os.path.join(LOG_DIR, "test")
    logger = DetectionLogger(log_dir=test_log_dir)

    # Simulate detections
    test_detections = [
        {"x1": 100, "y1": 200, "x2": 250, "y2": 350,
         "confidence": 0.85, "severity": "Medium", "area_percentage": 2.5},
        {"x1": 400, "y1": 50, "x2": 500, "y2": 120,
         "confidence": 0.72, "severity": "Small", "area_percentage": 0.8},
        {"x1": 50, "y1": 300, "x2": 350, "y2": 470,
         "confidence": 0.91, "severity": "Large", "area_percentage": 6.2},
    ]

    # Log detections
    summary = logger.log_detection("test_image_001.jpg", test_detections)
    print(f"\n  Image summary: {summary}")

    # Log another image with no detections
    summary2 = logger.log_detection("test_image_002.jpg", [])
    print(f"  Empty image summary: {summary2}")

    # Save and print
    json_path = logger.save_summary()
    logger.print_summary()

    # Verify files exist
    assert os.path.exists(logger.csv_path), "CSV file not created!"
    assert os.path.exists(json_path), "JSON file not created!"

    print(f"\n  [PASS] CSV created: {logger.csv_path}")
    print(f"  [PASS] JSON created: {json_path}")
    print("  ALL TESTS PASSED")
    print()


if __name__ == "__main__":
    _run_tests()
