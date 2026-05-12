# 🚗 Real-Time Pothole Detection and Management System

A custom-trained YOLOv8 computer vision system that detects potholes in images and videos, classifies their severity (Small, Medium, Large), and counts them for road maintenance management.

## 🚀 Features
- **YOLOv8 Detection:** Accurate and fast bounding box detection.
- **Severity Classification:** Automatically categorizes potholes based on their relative size.
- **Pothole Counting:** Displays the total number of detected potholes per frame.
- **Custom Scripts:** Easy-to-use scripts for training (`train.py`), detection (`detect.py`), and model exporting (`export_model.py`).

## 🛠️ Installation & Setup

1. Clone the repository to your local machine.
2. Install the required dependencies using Python 3.11+:
   ```bash
   pip install -r requirements.txt
   ```

## 🧠 How to Run Detection
You can test the model on your own images using the command line!

```powershell
python detect.py --source "path_to_your_image.jpg"
```
*The output image with bounding boxes and severity labels will be saved in the `outputs/images/` folder.*

## 📚 Documentation
Please check out the [Colab Training Guide](Colab_Training_Guide.md) if you want to train the model from scratch on a free Google Colab GPU!
