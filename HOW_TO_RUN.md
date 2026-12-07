# 🔥 How to Run YOLOv8 Fire and Smoke Detection

## ✅ Installation Complete

All required packages have been installed successfully:
- `ultralytics` (YOLOv8)
- `roboflow` (for dataset management)
- PyTorch and dependencies

## 🚀 Quick Start - 3 Ways to Run

### **Method 1: Command Line** (Recommended for Quick Testing)

#### Using the Custom Trained Model (Best Results):
```powershell
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.25 source=demo.mp4 save=True
```

#### Using Different Sources:
```powershell
# On an image file
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.25 source=path/to/image.jpg save=True

# On a video file
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.25 source=path/to/video.mp4 save=True

# On webcam (real-time)
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.25 source=0 save=True

# On a URL
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.25 source=https://example.com/video.mp4 save=True
```

---

### **Method 2: Python Script** (Recommended for Integration)

Run the provided Python script:
```powershell
python run_detection.py
```

Or create your own custom script:
```python
from ultralytics import YOLO

# Load the custom trained model
model = YOLO('runs/detect/train/weights/best.pt')

# Run inference
results = model.predict(
    source='demo.mp4',
    conf=0.25,
    save=True,
    project='output',
    name='my_detection'
)

print("Detection complete!")
```

---

### **Method 3: Jupyter Notebook** (For Training & Experimentation)

```powershell
jupyter notebook
```

Then open: `train-yolov8-early-fire&smoke-detection-on-custom-dataset.ipynb`

This notebook contains the complete pipeline:
1. Install YOLOv8
2. Download custom dataset from Roboflow
3. Train the model
4. Validate the model
5. Run inference

---

## 📊 Test Results

**Latest Detection Run:**
- ✅ Successfully detected **Fire** in multiple frames
- ✅ Successfully detected **Smoke** in multiple frames
- ⚡ Average inference speed: ~435ms per frame (CPU)
- 📁 Results saved to: `runs/detect/predict3/`

---

## 📁 Output Locations

Results are saved in different locations depending on the method used:

| Method | Output Directory |
|--------|-----------------|
| YOLO CLI | `runs/detect/predict/` (increments: predict, predict2, predict3, ...) |
| Python Script | `output/detection_results/` |
| Custom Script | Wherever you specify in the `project` parameter |

Each output contains:
- Annotated images/video with bounding boxes
- Labels showing detected classes (Fire/Smoke)
- Confidence scores

---

## ⚙️ Configuration Options

### Model Selection:
- **`runs/detect/train/weights/best.pt`** - Custom trained model (RECOMMENDED for fire/smoke)
- **`yolov8n.pt`** - Nano model (fastest, general purpose)
- **`yolov8s.pt`** - Small model (balanced, general purpose)

### Key Parameters:
- **`conf=0.25`**: Confidence threshold (0-1)
  - Lower (0.1-0.3) = more detections, more false positives
  - Higher (0.5-0.9) = fewer detections, more accurate
  
- **`task=detect`**: Object detection task
- **`mode=predict`**: Inference mode (vs train/val)
- **`save=True`**: Save annotated results

### Advanced Options:
```powershell
yolo task=detect mode=predict \
    model=runs/detect/train/weights/best.pt \
    conf=0.4 \
    iou=0.5 \
    source=video.mp4 \
    save=True \
    save_txt=True \
    save_conf=True \
    show_labels=True \
    show_conf=True \
    line_width=2
```

---

## 🎯 Common Use Cases

### 1. **Batch Processing Multiple Videos:**
```python
from ultralytics import YOLO
import os

model = YOLO('runs/detect/train/weights/best.pt')
video_folder = 'path/to/videos'

for video_file in os.listdir(video_folder):
    if video_file.endswith('.mp4'):
        model.predict(
            source=os.path.join(video_folder, video_file),
            conf=0.25,
            save=True
        )
```

### 2. **Real-time Webcam Detection:**
```powershell
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.25 source=0 show=True
```

### 3. **Save Detection Coordinates:**
```powershell
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.25 source=demo.mp4 save=True save_txt=True
```

This will save `.txt` files with bounding box coordinates for each detection.

---

## 📈 Model Performance

Based on the training results in `runs/detect/train/`:
- Check `results.png` for loss curves and mAP scores
- Check `confusion_matrix.png` for detection accuracy
- Check `val_batch0_pred.jpg` for validation predictions

---

## 🔧 Troubleshooting

### Issue: "yolo command not found"
**Solution:** Ensure ultralytics is installed:
```powershell
pip install ultralytics
```

### Issue: Slow inference
**Solutions:**
1. Use a smaller model: `yolov8n.pt` instead of `yolov8s.pt`
2. Reduce image size: Add `imgsz=480` parameter
3. Use GPU if available (requires CUDA installation)

### Issue: No detections
**Solutions:**
1. Lower confidence threshold: `conf=0.15`
2. Ensure you're using the custom trained model
3. Check if the video actually contains fire/smoke

### Issue: Too many false positives
**Solutions:**
1. Increase confidence threshold: `conf=0.5`
2. Fine-tune the model with more training data

---

## 📚 Additional Resources

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Ultralytics GitHub](https://github.com/ultralytics/ultralytics)
- [Roboflow](https://roboflow.com/) - For dataset management

---

## 🎓 Training Your Own Model

To train on your own custom dataset:

1. Prepare your dataset on Roboflow
2. Get your API key from Roboflow
3. Open the Jupyter notebook: `train-yolov8-early-fire&smoke-detection-on-custom-dataset.ipynb`
4. Update the API key and dataset information
5. Run all cells to train

Training command:
```powershell
yolo task=detect mode=train model=yolov8n.pt data=path/to/data.yaml epochs=100 imgsz=640
```

---

## ✨ Success!

You have successfully run YOLOv8 Fire and Smoke Detection! 🎉

The model has detected both fire and smoke in the demo video. Check the output folder to view the annotated results.
