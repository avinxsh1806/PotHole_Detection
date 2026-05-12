"""
run_demo.py — Integrated Demo Runner

A unified entry point to demonstrate the entire pothole detection pipeline.
Provides a menu-driven interface to run all modules: image detection,
video detection, webcam detection, model evaluation, and dataset exploration.

========================================================
TERMINAL COMMANDS:
    # Interactive menu
    python run_demo.py

    # Direct mode selection
    python run_demo.py --mode image --source "path/to/image.jpg"
    python run_demo.py --mode video --source "path/to/video.mp4"
    python run_demo.py --mode webcam
    python run_demo.py --mode evaluate
    python run_demo.py --mode explore
    python run_demo.py --mode test-all
========================================================

EXPECTED OUTPUT:
    ✅ Interactive menu for mode selection
    ✅ Runs the selected module with sensible defaults
    ✅ Reports results summary at the end

DEBUGGING:
    - Module import errors? Ensure all .py files are in the project root
    - Model not found? Run python train.py first
    - No images? Place images in data/dataset/.../test/images/
"""

import os
import sys
import argparse
import time


# ========================== CONFIG ==========================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(ROOT_DIR, "models", "best.pt")
FALLBACK_MODEL = "yolov8n.pt"
DATASET_DIR = os.path.join(
    ROOT_DIR, "data", "dataset",
    "Pothole Detection.v10-v5-rotation-only.yolov8"
)
TEST_IMAGES_DIR = os.path.join(DATASET_DIR, "test", "images")


# ========================== HELPERS ==========================
def get_model_path():
    """
    Resolve the best available model path.

    Returns:
        str: Path to model weights.
    """
    if os.path.exists(DEFAULT_MODEL):
        print(f"  Using trained model: {DEFAULT_MODEL}")
        return DEFAULT_MODEL
    else:
        print(f"  Trained model not found. Using base model: {FALLBACK_MODEL}")
        return FALLBACK_MODEL


def print_banner():
    """Print the application banner."""
    banner = """
============================================================
    POTHOLE DETECTION & MANAGEMENT SYSTEM
    ──────────────────────────────────────
    YOLOv8-based Detection with Severity Classification
============================================================
"""
    print(banner)


def print_menu():
    """Print the interactive menu."""
    print("""
  Select a mode:
  ──────────────────────────────────────────
  [1] Image Detection     — Detect on images
  [2] Video Detection     — Detect on video file
  [3] Webcam Detection    — Real-time webcam feed
  [4] Model Evaluation    — Run metrics & analysis
  [5] Dataset Exploration — Visualize dataset stats
  [6] Run All Tests       — Integration test suite
  [7] Verify Setup        — Check dataset & YOLO
  [0] Exit
  ──────────────────────────────────────────
""")


# ========================== MODE RUNNERS ==========================
def run_image_mode(source=None, model=None, conf=0.25):
    """
    Run image detection mode.

    Args:
        source (str, optional): Path to image or directory. Defaults to test images.
        model (str, optional): Model path.
        conf (float): Confidence threshold.
    """
    from detect_image import detect_image

    if source is None:
        # Default: first 5 test images
        import glob
        images = sorted(glob.glob(os.path.join(TEST_IMAGES_DIR, "*.jpg")))[:5]
        if not images:
            print("  No test images found. Provide --source manually.")
            return
        source = TEST_IMAGES_DIR
        print(f"  Using test images directory: {source}")

    model_path = model or get_model_path()

    print("\n  Starting image detection...")
    results = detect_image(source, model_path=model_path, conf_threshold=conf)
    if results:
        total = sum(r["total_potholes"] for r in results)
        print(f"\n  Demo complete: {len(results)} images, {total} total potholes detected.")


def run_video_mode(source=None, model=None, conf=0.25):
    """
    Run video detection mode.

    Args:
        source (str, optional): Path to video file.
        model (str, optional): Model path.
        conf (float): Confidence threshold.
    """
    from detect_video import detect_video

    if source is None:
        # Check for videos in data/videos/
        video_dir = os.path.join(ROOT_DIR, "data", "videos")
        if os.path.isdir(video_dir):
            videos = [f for f in os.listdir(video_dir)
                      if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
            if videos:
                source = os.path.join(video_dir, videos[0])
                print(f"  Using video: {source}")
            else:
                print("  No video files found in data/videos/")
                print("  Place a video file there or use --source <path>")
                return
        else:
            print("  No data/videos/ directory found.")
            print("  Provide a video with: python run_demo.py --mode video --source <path>")
            return

    model_path = model or get_model_path()
    detect_video(source, model_path=model_path, conf_threshold=conf, show=True)


def run_webcam_mode(model=None, conf=0.25, camera=0):
    """
    Run webcam detection mode.

    Args:
        model (str, optional): Model path.
        conf (float): Confidence threshold.
        camera (int): Camera index.
    """
    from detect_webcam import detect_webcam

    model_path = model or get_model_path()
    detect_webcam(camera_index=camera, model_path=model_path,
                  conf_threshold=conf, record=True)


def run_evaluate_mode(model=None, conf=0.25):
    """
    Run model evaluation mode.

    Args:
        model (str, optional): Model path.
        conf (float): Confidence threshold.
    """
    from evaluate import run_yolo_val, evaluate_severity_distribution
    from evaluate import generate_evaluation_plots, save_evaluation_report
    from evaluate import print_evaluation_summary, DATA_YAML

    model_path = model or get_model_path()

    print("\n  Running model evaluation...")
    start_time = time.time()

    # YOLO validation
    metrics = {}
    try:
        metrics, _ = run_yolo_val(model_path, DATA_YAML, conf=conf)
    except Exception as e:
        print(f"  YOLO validation error: {e}")
        metrics = {"error": str(e)}

    # Severity analysis
    severity_stats = {}
    try:
        severity_stats = evaluate_severity_distribution(model_path, conf=conf)
    except Exception as e:
        print(f"  Severity analysis error: {e}")

    if severity_stats and "error" not in severity_stats:
        generate_evaluation_plots(severity_stats)

    elapsed = time.time() - start_time
    save_evaluation_report(metrics, severity_stats, model_path, elapsed)
    print_evaluation_summary(metrics, severity_stats)


def run_explore_mode():
    """Run dataset exploration mode."""
    print("\n  Running dataset exploration...")
    os.system(f'"{sys.executable}" "{os.path.join(ROOT_DIR, "explore_dataset.py")}"')


def run_verify_mode():
    """Run verification scripts."""
    print("\n  Running dataset verification...")
    os.system(f'"{sys.executable}" "{os.path.join(ROOT_DIR, "verify_dataset.py")}"')
    print("\n  Running YOLO verification...")
    os.system(f'"{sys.executable}" "{os.path.join(ROOT_DIR, "verify_yolo.py")}"')


def run_integration_tests():
    """
    Run a comprehensive integration test suite.

    Tests all modules to verify they integrate correctly.
    """
    print("\n" + "=" * 60)
    print("  INTEGRATION TEST SUITE")
    print("=" * 60)

    results = {}

    # Test 1: Severity module
    print("\n  [TEST 1] Severity Module...")
    try:
        from severity import classify_severity, classify_severity_detailed
        from severity import get_severity_color, get_severity_from_bbox

        assert classify_severity(500, 100000) == "Small"
        assert classify_severity(5000, 100000) == "Large"
        detail = classify_severity_detailed(2000, 100000)
        assert "severity" in detail
        sev, col, pct = get_severity_from_bbox(0, 0, 100, 100, 640, 480)
        assert sev in ["Small", "Medium", "Large"]
        results["severity"] = "PASS"
        print("    PASS")
    except Exception as e:
        results["severity"] = f"FAIL: {e}"
        print(f"    FAIL: {e}")

    # Test 2: Logger module
    print("\n  [TEST 2] Logger Module...")
    try:
        from logger import DetectionLogger

        test_dir = os.path.join(ROOT_DIR, "outputs", "logs", "integration_test")
        logger = DetectionLogger(log_dir=test_dir)
        test_dets = [
            {"x1": 10, "y1": 20, "x2": 100, "y2": 120,
             "confidence": 0.9, "severity": "Medium", "area_percentage": 2.5}
        ]
        summary = logger.log_detection("test.jpg", test_dets)
        assert summary["total_potholes"] == 1
        json_path = logger.save_summary()
        assert os.path.exists(json_path)
        results["logger"] = "PASS"
        print("    PASS")
    except Exception as e:
        results["logger"] = f"FAIL: {e}"
        print(f"    FAIL: {e}")

    # Test 3: Image detection module (import only)
    print("\n  [TEST 3] Image Detection Module (import)...")
    try:
        from detect_image import detect_image, draw_detection, draw_summary_overlay
        results["detect_image_import"] = "PASS"
        print("    PASS")
    except Exception as e:
        results["detect_image_import"] = f"FAIL: {e}"
        print(f"    FAIL: {e}")

    # Test 4: Image detection on single test image
    print("\n  [TEST 4] Image Detection (single image)...")
    try:
        from detect_image import detect_image
        import glob

        test_images = sorted(glob.glob(os.path.join(TEST_IMAGES_DIR, "*.jpg")))
        if test_images:
            model_path = get_model_path()
            result = detect_image(test_images[0], model_path=model_path,
                                  conf_threshold=0.25, save=True)
            assert isinstance(result, list)
            results["detect_image_run"] = "PASS"
            print("    PASS")
        else:
            results["detect_image_run"] = "SKIP (no test images)"
            print("    SKIP (no test images)")
    except Exception as e:
        results["detect_image_run"] = f"FAIL: {e}"
        print(f"    FAIL: {e}")

    # Test 5: Video detection module (import only)
    print("\n  [TEST 5] Video Detection Module (import)...")
    try:
        from detect_video import detect_video
        results["detect_video_import"] = "PASS"
        print("    PASS")
    except Exception as e:
        results["detect_video_import"] = f"FAIL: {e}"
        print(f"    FAIL: {e}")

    # Test 6: Webcam detection module (import only)
    print("\n  [TEST 6] Webcam Detection Module (import)...")
    try:
        from detect_webcam import detect_webcam
        results["detect_webcam_import"] = "PASS"
        print("    PASS")
    except Exception as e:
        results["detect_webcam_import"] = f"FAIL: {e}"
        print(f"    FAIL: {e}")

    # Test 7: Evaluate module (import only)
    print("\n  [TEST 7] Evaluate Module (import)...")
    try:
        from evaluate import run_yolo_val, evaluate_severity_distribution
        from evaluate import generate_evaluation_plots
        results["evaluate_import"] = "PASS"
        print("    PASS")
    except Exception as e:
        results["evaluate_import"] = f"FAIL: {e}"
        print(f"    FAIL: {e}")

    # Summary
    print("\n" + "=" * 60)
    print("  INTEGRATION TEST RESULTS")
    print("=" * 60)
    passed = sum(1 for v in results.values() if v == "PASS")
    failed = sum(1 for v in results.values() if v.startswith("FAIL"))
    skipped = sum(1 for v in results.values() if v.startswith("SKIP"))

    for test, result in results.items():
        icon = "PASS" if result == "PASS" else ("SKIP" if result.startswith("SKIP") else "FAIL")
        print(f"  [{icon}] {test}")

    print(f"\n  Total: {len(results)} | Passed: {passed} | "
          f"Failed: {failed} | Skipped: {skipped}")

    if failed == 0:
        print("\n  ALL TESTS PASSED!")
    else:
        print(f"\n  {failed} test(s) failed. Review errors above.")

    print("=" * 60)
    return results


# ========================== INTERACTIVE MENU ==========================
def interactive_menu():
    """Run the interactive menu loop."""
    while True:
        print_menu()
        try:
            choice = input("  Enter choice [0-7]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            break

        if choice == "0":
            print("\n  Goodbye!")
            break
        elif choice == "1":
            source = input("  Image path (Enter for test images): ").strip() or None
            run_image_mode(source=source)
        elif choice == "2":
            source = input("  Video path: ").strip() or None
            run_video_mode(source=source)
        elif choice == "3":
            run_webcam_mode()
        elif choice == "4":
            run_evaluate_mode()
        elif choice == "5":
            run_explore_mode()
        elif choice == "6":
            run_integration_tests()
        elif choice == "7":
            run_verify_mode()
        else:
            print("  Invalid choice. Try again.")


# ========================== MAIN ==========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pothole Detection — Integrated Demo Runner"
    )
    parser.add_argument("--mode", type=str, default=None,
                        choices=["image", "video", "webcam", "evaluate",
                                 "explore", "verify", "test-all"],
                        help="Run mode (default: interactive menu)")
    parser.add_argument("--source", type=str, default=None,
                        help="Source path for image/video mode")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to YOLO model weights")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index for webcam mode (default: 0)")
    args = parser.parse_args()

    print_banner()

    if args.mode is None:
        # Interactive menu
        interactive_menu()
    elif args.mode == "image":
        run_image_mode(source=args.source, model=args.model, conf=args.conf)
    elif args.mode == "video":
        run_video_mode(source=args.source, model=args.model, conf=args.conf)
    elif args.mode == "webcam":
        run_webcam_mode(model=args.model, conf=args.conf, camera=args.camera)
    elif args.mode == "evaluate":
        run_evaluate_mode(model=args.model, conf=args.conf)
    elif args.mode == "explore":
        run_explore_mode()
    elif args.mode == "verify":
        run_verify_mode()
    elif args.mode == "test-all":
        run_integration_tests()
