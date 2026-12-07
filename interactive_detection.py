"""
🔥 Interactive Fire and Smoke Detection Script
Run this to detect fire and smoke in your videos!
"""

from ultralytics import YOLO
import os

def detect_fire_smoke():
    print("=" * 60)
    print("🔥 Fire and Smoke Detection System")
    print("=" * 60)
    print()
    
    # Model selection
    print("Available models:")
    print("  1. Custom Fire/Smoke Model (Recommended)")
    print("  2. YOLOv8n - Nano (Fast, General Purpose)")
    print("  3. YOLOv8s - Small (Balanced, General Purpose)")
    
    model_choice = input("\nChoose model (1/2/3) [1]: ").strip() or "1"
    
    if model_choice == "1":
        model_path = 'runs/detect/train/weights/best.pt'
        print("✅ Using Custom Fire/Smoke Model")
    elif model_choice == "2":
        model_path = 'yolov8n.pt'
        print("✅ Using YOLOv8 Nano")
    else:
        model_path = 'yolov8s.pt'
        print("✅ Using YOLOv8 Small")
    
    print()
    print("-" * 60)
    
    # Source selection
    print("\nWhat would you like to analyze?")
    print("  1. Video file")
    print("  2. Image file")
    print("  3. Webcam (real-time)")
    print("  4. Demo video (demo.mp4)")
    
    source_choice = input("\nChoose source (1/2/3/4) [4]: ").strip() or "4"
    
    if source_choice == "1":
        video_path = input("\nEnter video file path (or filename if in same folder): ").strip()
        source = video_path
    elif source_choice == "2":
        image_path = input("\nEnter image file path (or filename if in same folder): ").strip()
        source = image_path
    elif source_choice == "3":
        source = 0
        print("✅ Using Webcam")
    else:
        source = 'demo.mp4'
        print("✅ Using demo.mp4")
    
    # Confidence threshold
    print()
    conf_input = input("Confidence threshold (0.1-0.9) [0.25]: ").strip()
    try:
        conf = float(conf_input) if conf_input else 0.25
    except:
        conf = 0.25
    
    print()
    print("=" * 60)
    print("🚀 Starting Detection...")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Source: {source}")
    print(f"Confidence: {conf}")
    print()
    
    # Load model and run detection
    try:
        model = YOLO(model_path)
        
        results = model.predict(
            source=source,
            conf=conf,
            save=True,
            project='output',
            name='detection_results'
        )
        
        print()
        print("=" * 60)
        print("✅ Detection Complete!")
        print("=" * 60)
        print("📁 Results saved in: output/detection_results/")
        print()
        
    except FileNotFoundError:
        print()
        print("❌ Error: File not found!")
        print("Please check the file path and try again.")
        print()
    except Exception as e:
        print()
        print(f"❌ Error: {str(e)}")
        print()

if __name__ == "__main__":
    try:
        detect_fire_smoke()
    except KeyboardInterrupt:
        print("\n\n⚠️ Detection cancelled by user.")
    
    input("\nPress Enter to exit...")
