"""
verify_yolo.py — YOLOv8 Model Loading Verification Script

Verifies that the Ultralytics YOLOv8 framework is installed correctly,
the base model loads, and a quick inference test passes.

========================================================
TERMINAL COMMAND:
    python verify_yolo.py
========================================================

EXPECTED OUTPUT:
    ✅ Ultralytics installed and importable
    ✅ PyTorch installed with device info
    ✅ YOLOv8n base model loads
    ✅ Quick inference test passes
    ✅ Custom model loads (if best.pt exists)

DEBUGGING:
    - If ultralytics not found: pip install ultralytics
    - If torch not found: pip install torch torchvision
    - If CUDA not available, model will use CPU (slower but works)
    - If inference fails, check OpenCV installation: pip install opencv-python
"""

import os
import sys
import time
import numpy as np


# ========================== CONFIG ==========================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_MODEL = "yolov8n.pt"
CUSTOM_MODEL = os.path.join(ROOT_DIR, "models", "best.pt")
DATASET_DIR = os.path.join(
    ROOT_DIR, "data", "dataset",
    "Pothole Detection.v10-v5-rotation-only.yolov8"
)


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
def check_ultralytics():
    """
    Verify that the ultralytics package is installed and importable.

    Returns:
        bool: True if import succeeds.
    """
    print_header("STEP 1: Ultralytics Installation")

    try:
        import ultralytics
        version = ultralytics.__version__
        print_result("Ultralytics installed", True, f"v{version}")
        return True
    except ImportError:
        print_result("Ultralytics installed", False)
        print("     Install with: pip install ultralytics")
        return False


def check_torch():
    """
    Verify PyTorch installation and report device availability.

    Returns:
        str: Device string ('cuda' or 'cpu').
    """
    print_header("STEP 2: PyTorch & Device Check")

    try:
        import torch
        version = torch.__version__
        print_result("PyTorch installed", True, f"v{version}")

        cuda_available = torch.cuda.is_available()
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
            print_result("CUDA available", True, f"{gpu_name} ({gpu_mem:.1f} GB)")
            device = "cuda"
        else:
            print_result("CUDA available", False, "Using CPU (training will be slower)")
            device = "cpu"

        return device

    except ImportError:
        print_result("PyTorch installed", False)
        print("     Install with: pip install torch torchvision")
        return "cpu"


def check_opencv():
    """
    Verify OpenCV installation.

    Returns:
        bool: True if import succeeds.
    """
    print_header("STEP 3: OpenCV Check")

    try:
        import cv2
        version = cv2.__version__
        print_result("OpenCV installed", True, f"v{version}")
        return True
    except ImportError:
        print_result("OpenCV installed", False)
        print("     Install with: pip install opencv-python")
        return False


def check_base_model():
    """
    Load the YOLOv8n base model and verify it initializes correctly.

    Returns:
        bool: True if model loads successfully.
    """
    print_header("STEP 4: Base Model Loading (yolov8n.pt)")

    try:
        from ultralytics import YOLO

        start = time.time()
        model = YOLO(BASE_MODEL)
        load_time = time.time() - start

        print_result("YOLOv8n loaded", True, f"in {load_time:.2f}s")

        # Print model summary
        print(f"     Model type: {model.type}")
        print(f"     Task: {model.task}")

        return True

    except Exception as e:
        print_result("YOLOv8n loaded", False, str(e))
        return False


def check_inference():
    """
    Run a quick inference test on a dummy image to verify
    the full pipeline works end-to-end.

    Returns:
        bool: True if inference completes successfully.
    """
    print_header("STEP 5: Quick Inference Test")

    try:
        import cv2
        from ultralytics import YOLO

        # Create a dummy test image (640x640 random noise)
        dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

        model = YOLO(BASE_MODEL)
        start = time.time()
        results = model(dummy_img, verbose=False)
        inf_time = time.time() - start

        print_result("Inference on dummy image", True, f"in {inf_time:.2f}s")
        print(f"     Detections: {len(results[0].boxes)} objects")

        # Also test on a real dataset image if available
        test_images_dir = os.path.join(DATASET_DIR, "test", "images")
        if os.path.isdir(test_images_dir):
            real_images = [f for f in os.listdir(test_images_dir)
                           if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if real_images:
                real_path = os.path.join(test_images_dir, real_images[0])
                start = time.time()
                results = model(real_path, verbose=False)
                inf_time = time.time() - start
                print_result("Inference on real image", True,
                             f"{real_images[0]} in {inf_time:.2f}s, "
                             f"{len(results[0].boxes)} detections")

        return True

    except Exception as e:
        print_result("Inference test", False, str(e))
        return False


def check_custom_model():
    """
    Check if a custom-trained model (best.pt) exists and loads correctly.

    Returns:
        bool: True if model loads, None if not found.
    """
    print_header("STEP 6: Custom Model Check (best.pt)")

    if not os.path.exists(CUSTOM_MODEL):
        print(f"  ⏭️  Custom model not found at: {CUSTOM_MODEL}")
        print("     This is expected before training. Skipping.")
        return None

    try:
        from ultralytics import YOLO

        start = time.time()
        model = YOLO(CUSTOM_MODEL)
        load_time = time.time() - start

        print_result("Custom model loaded", True, f"in {load_time:.2f}s")
        return True

    except Exception as e:
        print_result("Custom model loaded", False, str(e))
        return False


# ========================== MAIN ==========================
def main():
    """Run all YOLO verification checks."""
    print("\n" + "=" * 60)
    print("  🤖 POTHOLE DETECTION — YOLO MODEL VERIFICATION")
    print("=" * 60)

    results = {}

    results["ultralytics"] = check_ultralytics()
    if not results["ultralytics"]:
        print("\n🛑 Cannot continue without ultralytics. Install and retry.")
        sys.exit(1)

    results["device"] = check_torch()
    results["opencv"] = check_opencv()
    results["base_model"] = check_base_model()
    results["inference"] = check_inference()
    results["custom_model"] = check_custom_model()

    # Summary
    print_header("VERIFICATION SUMMARY")

    all_critical_pass = all([
        results["ultralytics"],
        results["opencv"],
        results["base_model"],
        results["inference"]
    ])

    if all_critical_pass:
        print("\n  ✅ ALL CRITICAL CHECKS PASSED — Ready for training!")
        print(f"     Device: {results['device']}")
        if results["custom_model"] is None:
            print("     Custom model: Not yet trained (run train.py)")
        elif results["custom_model"]:
            print("     Custom model: ✅ Loaded successfully")
    else:
        print("\n  ❌ Some checks failed. Review above for details.")

    print()


if __name__ == "__main__":
    main()
