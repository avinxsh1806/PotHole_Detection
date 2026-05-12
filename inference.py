import cv2
import os
import numpy as np
from ultralytics import YOLO
import time

def classify_severity(bbox_area, img_area):
    """
    Classifies the severity of a pothole based on its area relative to the image size.
    """
    percentage = (bbox_area / img_area) * 100
    if percentage < 1.5:
        return "Small", (0, 255, 0)  # Green
    elif 1.5 <= percentage < 4.0:
        return "Medium", (0, 255, 255)  # Yellow
    else:
        return "Large", (0, 0, 255)  # Red

def draw_styled_box(img, box, label, color):
    """
    Draws a styled bounding box with a label.
    """
    x1, y1, x2, y2 = map(int, box)
    
    # Draw main box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    
    # Draw label background
    (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
    
    # Draw label text
    cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

def add_summary_overlay(img, count, avg_conf):
    """
    Adds a premium-looking summary overlay at the top of the image.
    """
    overlay = img.copy()
    h, w = img.shape[:2]
    
    # Top bar background
    cv2.rectangle(overlay, (0, 0), (w, 60), (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
    
    # Text info
    title = "POTHOLE DETECTION SYSTEM"
    stats = f"Count: {count} | Avg Confidence: {avg_conf:.2f}"
    
    cv2.putText(img, title, (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, stats, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    
    # Add timestamp
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(img, timestamp, (w - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)

def run_inference(source_path, model_path="yolov8n.pt"):
    print(f"Loading model: {model_path}...")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Create output directory
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)

    # Run detection
    results = model(source_path)

    for i, r in enumerate(results):
        img = r.orig_img.copy()
        img_h, img_w = img.shape[:2]
        img_area = img_h * img_w
        
        potholes = []
        conf_scores = []
        
        for box in r.boxes:
            coords = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            
            # Calculate area and severity
            x1, y1, x2, y2 = coords
            bbox_area = (x2 - x1) * (y2 - y1)
            severity, color = classify_severity(bbox_area, img_area)
            
            label = f"{severity} {conf:.2f}"
            draw_styled_box(img, coords, label, color)
            
            potholes.append({"coords": coords, "severity": severity, "conf": conf})
            conf_scores.append(conf)
        
        # Add summary overlay
        avg_conf = np.mean(conf_scores) if conf_scores else 0.0
        add_summary_overlay(img, len(potholes), avg_conf)
        
        # Save output
        filename = f"result_{i}.jpg"
        if hasattr(r, 'path'):
            filename = f"detected_{os.path.basename(r.path)}"
            
        save_path = os.path.join(output_dir, filename)
        cv2.imwrite(save_path, img)
        print(f"Processed: {filename} -> {len(potholes)} potholes found.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Pothole Detection Inference")
    parser.add_argument("--source", type=str, 
                        default="data/dataset/Pothole Detection.v10-v5-rotation-only.yolov8/test/images", 
                        help="Path to image or directory")
    parser.add_argument("--model", type=str, default="models/pothole_detection_model/weights/best.pt", help="Path to YOLO model weights")
    args = parser.parse_args()

    model_path = args.model
    if not os.path.exists(model_path):
        if model_path != "yolov8n.pt":
            print(f"Model {model_path} not found. Using default yolov8n.pt")
        model_path = "yolov8n.pt"
    
    if os.path.exists(args.source):
        run_inference(args.source, model_path=model_path)
    else:
        print(f"Source path {args.source} not found.")
