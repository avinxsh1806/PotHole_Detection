try:
    import ultralytics
    import cv2
    import torch
    print("Environment check passed!")
    print(f"Ultralytics version: {ultralytics.__version__}")
    print(f"OpenCV version: {cv2.__version__}")
    print(f"Torch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
except ImportError as e:
    print(f"Import error: {e}")
except Exception as e:
    print(f"An error occurred: {e}")