# 📊 Video-Specific Confidence Settings

## Your Test Results

| Video | Confidence Needed | Fire Detected | Smoke Detected | Notes |
|-------|------------------|---------------|----------------|-------|
| **demo.mp4** | 0.05 - 0.25 | ✅ Yes | ✅ Yes | Works well with default settings |
| **example_1.mp4** | 0.05 - 0.10 | ✅ Yes | ✅ Yes | Needs lower confidence (0.05-0.10) |
| **example_2.mp4** | 0.01 - 0.05 | ✅ Yes | ✅ Yes | Needs very low confidence (0.01) |

---

## 🎯 Recommendations for Different Videos

### **Option 1: Try progressively lower confidence**

If a video isn't detecting fire, try these in order:

```python
# Step 1: Start here (current default)
CONFIDENCE = 0.05

# Step 2: If no detection, try this
CONFIDENCE = 0.02

# Step 3: Still nothing? Go very low
CONFIDENCE = 0.01
```

### **Option 2: Use command line to test**

Test multiple confidence levels quickly:

```powershell
# For example_2.mp4 (your current video):
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.01 source=example_2.mp4 save=True

# For other videos, try:
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.03 source=your_video.mp4 save=True
```

---

## 🔍 Why Different Videos Need Different Confidence?

Different fire characteristics affect detection confidence:

| Fire Characteristic | Confidence Needed | Example |
|---------------------|-------------------|---------|
| **Large, bright flames** | 0.10 - 0.25 | Building fires, campfires |
| **Medium fires** | 0.05 - 0.10 | Kitchen fires, small outdoor fires |
| **Small/dim fires** | 0.01 - 0.05 | Candles, smoldering, early stage fires |
| **Indoor with poor lighting** | 0.01 - 0.03 | Dark room fires |
| **Outdoor with bright sun** | 0.02 - 0.08 | Daytime outdoor fires |
| **Lots of smoke, little fire** | 0.01 - 0.05 | Smoldering materials |

---

## ✅ Current Working Commands

### For example_1.mp4:
```powershell
# Works well with conf=0.05
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.05 source=example_1.mp4 save=True
```

### For example_2.mp4:
```powershell
# Needs very low conf=0.01
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.01 source=example_2.mp4 save=True
```

**Results saved to:** `runs/detect/predict10/`

---

## 🎬 Quick Script Usage

The `run_detection.py` script is now set with `CONFIDENCE = 0.05` by default.

**For example_2.mp4,** change line 39 to:
```python
CONFIDENCE = 0.01  # Very low for difficult videos
```

Then run:
```powershell
python run_detection.py
```

---

## 💡 Pro Tips

1. **Start Low**: For new videos, start with `conf=0.01` to ensure you catch everything
2. **Increase Gradually**: If too many false positives, increase by 0.02 at a time
3. **Check Output Video**: Always review the annotated video to verify detections
4. **Note the Pattern**: Keep track of which confidence works for which type of video

---

## 🚀 Universal Detection Command

If you want to be safe and detect fire in ANY video (with possible false positives):

```powershell
yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf=0.01 source=your_video.mp4 save=True
```

This ultra-low confidence will catch almost any fire, but may have more false alarms.

---

## 📈 Optimization Workflow

For each new video:

1. **First try:** `conf=0.05` (current default)
2. **If no detection:** Lower to `conf=0.01`
3. **If too many false positives:** Increase to `conf=0.10`
4. **Fine-tune:** Adjust by ±0.02 until satisfied

---

## Summary for Your Videos

✅ **example_1.mp4**: Use `CONFIDENCE = 0.05` or `conf=0.05`
✅ **example_2.mp4**: Use `CONFIDENCE = 0.01` or `conf=0.01`

Both are now successfully detecting fire and smoke! 🔥
