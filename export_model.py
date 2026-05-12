import os
# pyrefly: ignore [missing-import]
from ultralytics import YOLO

def export_model(model_path, format="onnx"):
    """
    Exports the trained model to different formats for optimization.
    """
    root_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Resolve absolute path
    if not os.path.isabs(model_path):
        model_path = os.path.join(root_dir, model_path)

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}.")
        return

    try:
        model = YOLO(model_path)
        print(f"Exporting model to {format} format...")
        path = model.export(format=format)
        print(f"Export completed. Model saved at: {path}")
    except Exception as e:
        print(f"An error occurred during export: {e}")

if __name__ == "__main__":
    root = os.path.dirname(os.path.abspath(__file__))
    trained_model = os.path.join(root, "models", "pothole_detection_model", "weights", "best.pt")
    export_model(trained_model, format="onnx")
