# 🚀 Full Google Colab Training Guide (High Accuracy)

Training YOLOv8 locally on a CPU can take hours, but Google Colab provides free GPUs that can train the model in minutes! Follow this step-by-step guide to run the high-accuracy training pipeline.

## Step 1: Set Up Google Colab
1. Open [Google Colab](https://colab.research.google.com/) and create a **New Notebook**.
2. **Enable the GPU:**
   - Go to `Edit` > `Notebook settings` (or `Runtime` > `Change runtime type`).
   - Under **Hardware accelerator**, select **T4 GPU** and click **Save**.

## Step 2: Run the Training Pipeline
In your Colab notebook, copy and paste the following blocks of code into separate cells and run them one by one.

### Cell 1: Install Dependencies
```python
!pip install ultralytics
import ultralytics
ultralytics.checks() # This verifies the GPU is recognized
```

### Cell 2: Mount Google Drive Safely
*(You will be prompted to grant Colab access to your Google Drive.)*
```python
from google.colab import drive
try:
    drive.mount('/content/drive')
except ValueError:
    print("✅ Drive is already mounted! Proceeding...")
```

### Cell 3: Copy Dataset & Generate Config
*(Make sure `drive_path` exactly matches where your dataset folder is located in Google Drive!)*
```python
import os
import shutil

# 1. Define the path where you uploaded the folder in Google Drive
drive_path = "/content/drive/MyDrive/Pothole Detection.v10-v5-rotation-only.yolov8"
local_path = "/content/dataset"

# Verify the Google Drive path exists
if not os.path.exists(drive_path):
    print(f"❌ Error: Could not find the folder at {drive_path}")
    print("Please check the 'Files' tab on the left, find your folder in 'drive', right-click it, and select 'Copy path'. Update the drive_path variable above.")
else:
    # 2. Copy to local storage for faster GPU training
    if not os.path.exists(local_path):
        print("Copying dataset from Google Drive... This might take a minute.")
        shutil.copytree(drive_path, local_path)
        print("✅ Dataset copied successfully!")
    else:
        print("✅ Dataset already exists locally.")

    # 3. Generate data.yaml dynamically
    yaml_content = f"""
path: {local_path}
train: train/images
val: valid/images
test: test/images

nc: 1
names: ['pothole']
"""
    with open('/content/data.yaml', 'w') as f:
        f.write(yaml_content)
    print("✅ data.yaml created successfully!")
```

### Cell 4: Start High-Accuracy Training!
```python
from ultralytics import YOLO

# Load a pre-trained Medium model for higher accuracy
model = YOLO('yolov8m.pt')

# Train the model
results = model.train(
    data='/content/data.yaml',
    epochs=200,          # Train for longer
    imgsz=800,           # Higher resolution for small potholes
    batch=8,             # Lowered batch size to prevent out-of-memory errors
    device=0,            # Forces it to use the GPU
    project='/content/drive/MyDrive/Pothole_Models', # Saves results directly to your Drive!
    name='high_accuracy_run',
    save=True,           # Ensure checkpoints are saved
    save_period=5        # Save a backup checkpoint every 5 epochs
)
```

---

## Step 3: Test on Your Own Images right in Colab!

If you want to test the model immediately on an image you found on the internet or took with your phone:

1. Download a picture of a pothole to your computer.
2. In Colab, open the **Files** tab (📁 on the left).
3. **Drag and drop** your picture into the blank space below the folders to upload it (for example, name it `my_road.jpg`).
4. Run this cell at the bottom of your notebook:

### Cell 5: Run Inference
```python
import cv2
from ultralytics import YOLO
from google.colab.patches import cv2_imshow

# Load your newly trained weights
model = YOLO('/content/drive/MyDrive/Pothole_Models/high_accuracy_run/weights/best.pt')

# Tell the model to find the potholes in your uploaded image
image_path = 'my_road.jpg'
results = model(image_path)

# Draw the boxes and show the result!
annotated_image = results[0].plot()
cv2_imshow(annotated_image)
```

## Step 4: Download for Local Use
Because we set the `project` argument to your Google Drive, your trained weights are safely stored there! 
1. Go to your Google Drive.
2. Navigate to `Pothole_Models` > `high_accuracy_run` > `weights`.
3. Download the `best.pt` file.
4. Replace the old file in your local `C:\Users\User\OneDrive\Desktop\PotHole\models\` directory with this new powerhouse model.

---

## Step 5: How to Resume Interrupted Training

If your Colab session crashes or disconnects halfway through your 200 epochs, **do not panic!** YOLO automatically saves a checkpoint after every single epoch (and backup checkpoints every 5 epochs) for exactly this reason. The resume file is called `last.pt`.

To resume your training from exactly where it left off, follow these exact steps:

1. **Re-open your Colab notebook.**
2. **Re-run Setup Cells:** You MUST re-run **Cell 1**, **Cell 2**, and **Cell 3**. This reconnects your Google Drive and prepares the environment.
3. **DO NOT run Cell 4:** If you run the original training cell, it will start over from Epoch 1!
4. **Create a New Cell:** Scroll to the very bottom of your notebook, hover below the last cell, and click the **`+ Code`** button.
5. **Paste and Run the Resumption Code:** Copy the code below, paste it into your brand new cell, and press the Play button to resume exactly where you left off.

### Resumption Cell (Paste this in a new cell)
```python
from ultralytics import YOLO

# 1. Point the model directly to the last saved checkpoint in your Drive!
# (Make sure this path perfectly matches where your last.pt is saved)
model = YOLO('/content/drive/MyDrive/Pothole_Models/high_accuracy_run/weights/last.pt')

# 2. Tell the model to pick up exactly where it left off
results = model.train(resume=True)
```
*(Note: You do not need to specify `epochs` or `imgsz` when resuming, because `last.pt` remembers all of your original settings!)*
