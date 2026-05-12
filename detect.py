import cv2
import os
import glob
import sys
from ultralytics import YOLO

def classify_severity(bbox_area, img_area):
    percentage = (bbox_area / img_area) * 100
    if percentage < 2.0:
        return "Small", (0, 255, 0)
    elif 2.0 <= percentage < 5.0:
        return "Medium", (0, 255, 255)
    else:
        return "Large", (0, 0, 255)

def run_detection(source_path, model_path="yolov8n.pt"):
    root_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Resolve model path
    if not os.path.isabs(model_path) and model_path != "yolov8n.pt":
        model_path = os.path.join(root_dir, model_path)

    if not os.path.exists(model_path) and model_path != "yolov8n.pt":
        print(f"Warning: {model_path} not found. Using yolov8n.pt")
        model_path = "yolov8n.pt"

    try:
        model = YOLO(model_path)
        # We lowered the confidence threshold to 0.15 (15%) to detect harder-to-see potholes.
        # iou=0.45 helps prevent duplicate overlapping boxes on the same pothole.
        results = model(source_path, stream=True, conf=0.15, iou=0.45)
    except Exception as e:
        print(f"Inference error: {e}")
        return

    for r in results:
        img = r.orig_img
        img_h, img_w = img.shape[:2]
        img_area = img_h * img_w
        
        annotated_img = img.copy()
        pothole_count = 0
        
        for box in r.boxes:
            pothole_count += 1
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            
            bbox_area = (x2 - x1) * (y2 - y1)
            severity, color = classify_severity(bbox_area, img_area)
            
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 3)
            label = f"Pothole: {severity} ({conf:.2f})"
            cv2.putText(annotated_img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        summary_text = f"Total Potholes: {pothole_count}"
        cv2.putText(annotated_img, summary_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)

        output_dir = os.path.join(root_dir, "outputs", "images")
        os.makedirs(output_dir, exist_ok=True)
        
        base_name = os.path.basename(r.path) if hasattr(r, 'path') else "result.jpg"
        output_path = os.path.join(output_dir, f"detected_{base_name}")
        
        cv2.imwrite(output_path, annotated_img)
        print(f"Detected {pothole_count} potholes in {base_name}. Result: {output_path}")

if __name__ == "__main__":
    import glob
    root = os.path.dirname(os.path.abspath(__file__))
    
    # Path to trained model (Fixed the path to where the model actually exists!)
    trained_model = os.path.join(root, "models", "train", "weights", "best.pt")
    
    # Ask the user for the image path directly in the terminal
    user_image_path = input("👉 Please enter the full path to your image: ").strip()

    # Remove quotes if the user copied them from Windows
    if user_image_path.startswith('"') and user_image_path.endswith('"'):
        user_image_path = user_image_path[1:-1]

    if os.path.exists(user_image_path):
        print(f"\n🔍 Running pothole detection on: {user_image_path}")
        run_detection(user_image_path, model_path=trained_model)
    else:
        print(f"\n❌ Error: Could not find the image at '{user_image_path}'")
        print("Please check the path and try again.")
