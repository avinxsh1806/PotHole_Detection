# Pothole Detection and Management System - Project Guide

This guide provides a comprehensive overview of the theory, setup, and implementation details for building a custom YOLOv8-based pothole detection system.

## 1. Introduction
The goal of this project is to detect road potholes in real-time and classify them by severity (Small, Medium, Large) to assist in road maintenance management.

## 2. Data Annotation
Proper annotation is critical for model accuracy.
- **Tools**: [Roboflow](https://roboflow.com/) is recommended for its ease of use and YOLO export support. Alternative: CVAT or LabelImg.
- **YOLO Format**: Each image has a corresponding `.txt` file. Each line in the text file represents a bounding box:
  `<class_id> <x_center> <y_center> <width> <height>`
  (Coordinates are normalized between 0 and 1).
- **Labeling Process**:
    1. Draw tight bounding boxes around each pothole.
    2. Ensure consistency (don't label half-visible potholes in some images but not others).
    3. If classifying by severity at the *annotation* stage, create multiple classes (e.g., `pothole_small`, `pothole_medium`). However, in this project, we calculate severity dynamically based on bounding box area.

## 3. YOLO Model Selection
- **YOLOv8 vs YOLOv10**:
    - **YOLOv8**: Highly stable, excellent documentation, and wide deployment support. Best for most production use cases.
    - **YOLOv10**: NMS-free training (faster inference), but slightly newer with potentially fewer optimized deployment paths for edge devices currently.
- **Model Variants**:
    - `yolov8n` (Nano): Fastest, suitable for mobile/edge.
    - `yolov8s` (Small): Good balance of speed and accuracy.
    - `yolov8m/l/x`: Higher accuracy but slower; requires better GPUs.

## 4. Dataset Preprocessing
- **Resizing**: Typically 640x640 for YOLOv8.
- **Augmentation**: Useful for potholes include:
    - Horizontal Flip
    - Brightness/Contrast adjustments (to simulate different lighting)
    - Grayscale (to simulate low light)
    - Blur (to simulate motion blur)
- **Split**: 70% Train, 20% Validation, 10% Test.

## 5. Training Setup
- **Environment**: Python 3.8+, PyTorch, Ultralytics.
- **GPU**: NVIDIA GPU with CUDA is highly recommended. Google Colab provides free T4 GPUs.
- **Folder Structure**:
    ```
    /data/dataset/
        /train/
            /images
            /labels
        /valid/
            /images
            /labels
        data.yaml
    ```

## 6. Evaluation Metrics
- **Precision**: How many detections were actually potholes?
- **Recall**: How many of the actual potholes did the model find?
- **mAP@.5**: Mean Average Precision at IoU threshold 0.5. Standard metric for object detection.
- **mAP@.5:.95**: More stringent metric, averaging across different IoU thresholds.

## 7. Severity Classification Logic
Since pothole size is relative to the camera's distance and angle, we use a percentage-based approach:
- **Small**: Area < 2% of image area.
- **Medium**: 2% <= Area < 5% of image area.
- **Large**: Area >= 5% of image area.
*(Note: These thresholds should be calibrated based on the specific camera mounting height).*

## 8. Real-World Challenges
- **Lighting**: Use augmentations and high dynamic range (HDR) images if possible.
- **Weather**: Train with images of wet roads and water-filled potholes.
- **Motion Blur**: Use high shutter speed cameras or data augmentation to make the model robust.
