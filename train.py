"""
train.py — YOLOv8 Model Training Script

Trains a YOLOv8 model on the pothole detection dataset and saves
the best weights to models/best.pt for use by the detection pipeline.

========================================================
TERMINAL COMMAND:
    python train.py
    python train.py --epochs 100 --batch 16 --imgsz 640
========================================================

EXPECTED OUTPUT:
    ✅ Training starts with progress bar
    ✅ Validation metrics reported per epoch
    ✅ best.pt saved to models/best.pt
    ✅ Training plots saved to models/train/

DEBUGGING:
    - OOM errors: Reduce --batch (try 4 or 2)
    - Slow training on CPU: Use Google Colab with GPU
    - data.yaml not found: Run verify_dataset.py first
    - If training is interrupted, resume with --resume flag
"""

import os
import sys
import shutil
import argparse

# ========================== DEPENDENCY CHECK ==========================
try:
    import torch
    from ultralytics import YOLO
except ImportError as e:
    print(f"Error: Missing dependency — {e}")
    print("Install with: pip install ultralytics torch torchvision")
    sys.exit(1)


# ========================== CONFIG ==========================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_YAML = os.path.join(ROOT_DIR, "data.yaml")
PROJECT_DIR = os.path.join(ROOT_DIR, "models")
BEST_MODEL_DEST = os.path.join(ROOT_DIR, "models", "best.pt")


# ========================== TRAINING ==========================
def train_model(epochs=50, batch=8, imgsz=640, resume=False):
    """
    Train a YOLOv8n model on the pothole detection dataset.

    Args:
        epochs (int): Number of training epochs.
        batch (int): Batch size (reduce if OOM).
        imgsz (int): Input image size.
        resume (bool): Resume training from last checkpoint.

    Returns:
        str: Path to the best model weights.
    """
    # Validate data.yaml exists
    if not os.path.exists(DATA_YAML):
        print(f"❌ data.yaml not found at: {DATA_YAML}")
        print("   Run verify_dataset.py first to check your setup.")
        return None

    # Determine device
    device = 0 if torch.cuda.is_available() else "cpu"

    # Load base model
    print("=" * 60)
    print("  🚀 POTHOLE DETECTION — MODEL TRAINING")
    print("=" * 60)
    print(f"\n  📄 Data config: {DATA_YAML}")
    print(f"  📁 Output dir:  {PROJECT_DIR}")
    print(f"  🖥️  Device:      {'CUDA GPU' if device == 0 else 'CPU'}")
    print(f"  📊 Epochs:      {epochs}")
    print(f"  📦 Batch size:  {batch}")
    print(f"  📐 Image size:  {imgsz}")
    print(f"  🔄 Resume:      {resume}")
    print()

    model = YOLO("yolov8n.pt")

    # Train
    try:
        results = model.train(
            data=DATA_YAML,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device=device,
            name="train",
            project=PROJECT_DIR,
            exist_ok=True,
            patience=15,          # Early stopping patience
            save=True,            # Save checkpoints
            save_period=10,       # Save every 10 epochs
            plots=True,           # Generate training plots
            verbose=True,
        )

        # Copy best.pt to models/best.pt for easy access
        train_best = os.path.join(PROJECT_DIR, "train", "weights", "best.pt")
        if os.path.exists(train_best):
            shutil.copy2(train_best, BEST_MODEL_DEST)
            print(f"\n  ✅ Training complete!")
            print(f"  📁 Best model copied to: {BEST_MODEL_DEST}")
            print(f"  📁 Full results in: {os.path.join(PROJECT_DIR, 'train')}")
        else:
            print(f"\n  ⚠️  Training completed but best.pt not found at expected path.")
            print(f"     Check {os.path.join(PROJECT_DIR, 'train')} manually.")

        return BEST_MODEL_DEST

    except Exception as e:
        print(f"\n  ❌ Training error: {e}")
        print("\n  💡 Troubleshooting:")
        print("     - OOM? Try: python train.py --batch 4")
        print("     - Slow? Use Google Colab with GPU runtime")
        print("     - Data issue? Run: python verify_dataset.py")
        return None


# ========================== MAIN ==========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8 Pothole Detection Model")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs (default: 50)")
    parser.add_argument("--batch", type=int, default=8,
                        help="Batch size (default: 8, reduce if OOM)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Input image size (default: 640)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from last checkpoint")
    args = parser.parse_args()

    best_path = train_model(
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        resume=args.resume,
    )

    if best_path and os.path.exists(best_path):
        print(f"\n  🎉 Model ready at: {best_path}")
        print("  Next step: python detect_image.py --source <image_path>")
    else:
        print("\n  ⚠️  Training did not produce a model. Check errors above.")
