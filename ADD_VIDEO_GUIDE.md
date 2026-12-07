# 🎬 How to Add Your Own Video - Quick Guide

## ✅ Method 1: Interactive Script (EASIEST!)

Just run this script and it will ask you for the video path:

```powershell
python interactive_detection.py
```

It will prompt you for:
- Which model to use
- Video/image path
- Confidence threshold

**No need to edit any code!** ✨

---

## ✅ Method 2: Edit run_detection.py

1. Open `run_detection.py`
2. Find line 28: `VIDEO_PATH = 'demo.mp4'`
3. Change it to one of these:

```python
# If video is in same folder:
VIDEO_PATH = 'my_video.mp4'

# If video is somewhere else (full path):
VIDEO_PATH = r'C:\Users\mguif\Videos\my_video.mp4'

# For images:
VIDEO_PATH = 'my_image.jpg'

# For webcam:
VIDEO_PATH = 0
```

4. Save the file
5. Run: `python run_detection.py`

---

## ✅ Method 3: Command Line (FLEXIBLE!)

Put your video **anywhere** and just provide the path:

```powershell
# Video in same folder:
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.25 source=my_video.mp4 save=True

# Video in different location:
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.25 source="C:\Users\mguif\Videos\my_video.mp4" save=True

# On webcam:
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.25 source=0 save=True
```

---

## 📁 Recommended: Put Videos in Project Folder

For simplicity, copy your videos here:

```
YOLOv8-Fire-and-Smoke-Detection/
├── demo.mp4
├── video1.mp4          ← Your videos here
├── video2.mp4          ← Your videos here
├── fire_test.mp4       ← Your videos here
└── ...
```

Then you only need the filename:
```powershell
python interactive_detection.py
# When prompted, just type: video1.mp4
```

---

## 🎯 Quick Examples

### Example 1: Detect in "fire_test.mp4" in same folder
```powershell
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.25 source=fire_test.mp4 save=True
```

### Example 2: Detect in video on Desktop
```powershell
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.25 source="C:\Users\mguif\Desktop\test_video.mp4" save=True
```

### Example 3: Detect from URL
```powershell
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.25 source="https://example.com/video.mp4" save=True
```

---

## 📤 Output Location

Results are always saved in:
- `runs/detect/predict/` (for command line)
- `output/detection_results/` (for Python scripts)

---

## 💡 Pro Tips

1. **Use full paths** if video is not in project folder
2. **Put `r` before path** to avoid escape character issues: `r'C:\path\to\video.mp4'`
3. **Use quotes** around paths with spaces: `"C:\My Videos\test.mp4"`
4. **Supported formats**: `.mp4`, `.avi`, `.mov`, `.mkv`, `.jpg`, `.png`, etc.

---

## 🚀 Quickest Way Right Now

1. Copy your video to the project folder
2. Run: `python interactive_detection.py`
3. Choose option 1 (video file)
4. Type your video filename
5. Done! ✅
