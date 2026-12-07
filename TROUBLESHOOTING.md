# 🔥 Fire/Smoke Not Detected? Troubleshooting Guide

## ✅ THE SOLUTION

### Problem: Model was not detecting fire in your video

**Root Cause:** The confidence threshold (0.25) was too high for your video.

**Solution:** Lower the confidence threshold to 0.05 - 0.15

---

## 🎯 Quick Fix

### Method 1: Using run_detection.py (Easiest)

1. Open `run_detection.py`
2. Find line ~40: `CONFIDENCE = 0.1`
3. Change it based on results:

```python
# If NO detections → Lower it:
CONFIDENCE = 0.05  # More sensitive

# If TOO MANY false alarms → Raise it:
CONFIDENCE = 0.2   # More selective

# Balanced (recommended):
CONFIDENCE = 0.1   # Good starting point
```

4. Run: `python run_detection.py`

---

### Method 2: Command Line

```powershell
# Try different confidence levels:

# Very sensitive (more detections):
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.05 source=your_video.mp4 save=True

# Balanced:
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.1 source=your_video.mp4 save=True

# More selective:
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.2 source=your_video.mp4 save=True
```

---

## 🔍 Understanding Confidence Threshold

| Confidence | Result | When to Use |
|------------|--------|-------------|
| **0.05** | Many detections, some false positives | When missing detections |
| **0.10** | Balanced (RECOMMENDED) | General use |
| **0.15** | Fewer detections, more accurate | Small fires/smoke |
| **0.20** | Very selective | Large, clear fires only |
| **0.25+** | Minimal detections | Very confident detections only |

---

## ❓ Common Issues & Solutions

### Issue 1: "No detections" in your fire video
**Solutions:**
1. ✅ **Lower confidence** to 0.05-0.10
2. ✅ **Check lighting** - Very dark videos may fail
3. ✅ **Check fire size** - Very small fires might not be detected
4. ✅ **Try different part** of video - Some frames may work better

### Issue 2: "Detecting chairs/TVs instead of fire"
**Problem:** Using wrong model (general COCO model instead of fire/smoke model)

**Solution:** 
- Make sure `run_detection.py` line 4 says:
  ```python
  model_path='runs/detect/train/weights/best.pt'
  ```
- NOT: `model_path='yolov8n.pt'`

### Issue 3: "Too many false detections"
**Solutions:**
1. ✅ **Raise confidence** to 0.2-0.3
2. ✅ **Check video quality** - Blurry videos cause false positives
3. ✅ **Consider retraining** model with more diverse data

### Issue 4: "Model file not found"
**Error:** `FileNotFoundError: runs/detect/train/weights/best.pt`

**Solutions:**
1. Check if file exists: `ls runs/detect/train/weights/`
2. If missing, train the model using the Jupyter notebook
3. Or use general model: `model_path='yolov8n.pt'`

---

## 🧪 Testing Different Confidence Levels

Run this to test multiple confidence levels at once:

```powershell
# Test conf=0.05
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.05 source=your_video.mp4 save=True project=test_output name=conf_005

# Test conf=0.10
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.10 source=your_video.mp4 save=True project=test_output name=conf_010

# Test conf=0.20
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.20 source=your_video.mp4 save=True project=test_output name=conf_020
```

Then compare results in:
- `test_output/conf_005/`
- `test_output/conf_010/`
- `test_output/conf_020/`

---

## 📊 Your Case: example_1.mp4

**What happened:**
1. ❌ conf=0.25 → No detections
2. ✅ conf=0.05 → **Successfully detected Fire and Smoke!**

**Result:** Lowering confidence from 0.25 to 0.05 solved the issue.

**Recommendation:** Use `CONFIDENCE = 0.1` in your script for a good balance.

---

## 🎬 Optimizing for Your Videos

### For Indoor Fires:
```python
CONFIDENCE = 0.08  # Indoor fires often have less smoke
```

### For Outdoor Fires:
```python
CONFIDENCE = 0.12  # Outdoor fires may have more smoke and variation
```

### For Small Fires (candles, matches):
```python
CONFIDENCE = 0.05  # Need high sensitivity
```

### For Large Fires (building fires):
```python
CONFIDENCE = 0.15  # Can afford to be more selective
```

---

## 🔧 Advanced: Other Parameters to Adjust

If confidence adjustment isn't enough, try these:

```python
model.predict(
    source='video.mp4',
    conf=0.1,           # Confidence threshold
    iou=0.5,            # Overlap threshold (try 0.3-0.7)
    imgsz=640,          # Image size (try 480, 640, 800)
    max_det=10,         # Max detections per image
    classes=[0, 1],     # Only detect specific classes (0=fire, 1=smoke)
    save=True
)
```

---

## ✅ Best Practices

1. **Start low, go high:** Begin with conf=0.05, then increase if too many false positives
2. **Test on samples:** Test on a few frames first before processing entire video
3. **Visual inspection:** Always check the output video to validate detections
4. **Document settings:** Note which confidence works for which type of video
5. **Model retraining:** If model consistently fails, consider retraining with similar examples

---

## 📞 Quick Reference Commands

```powershell
# Your working command (from successful test):
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.05 source=example_1.mp4 save=True

# View results:
explorer runs\detect\predict9

# Run with Python script:
python run_detection.py
# (Make sure CONFIDENCE = 0.1 in the script)
```

---

## 🎯 Summary

**The key lesson:** The confidence threshold is critical for detection success. Your video needed `conf=0.05` instead of the default `0.25`.

**Updated script:** `run_detection.py` now has a configurable `CONFIDENCE` variable (set to 0.1 by default) that you can easily adjust.

**Results location:** Check `runs\detect\predict9\` to see your successfully annotated video! 🎉
