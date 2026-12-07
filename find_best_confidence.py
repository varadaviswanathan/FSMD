"""
🔥 Auto-Detect Best Confidence Level
This script tries multiple confidence levels and shows which works best
"""

from ultralytics import YOLO
import os

def test_multiple_confidence_levels(video_path):
    """
    Test fire detection with multiple confidence levels
    """
    print("=" * 70)
    print("🔥 Fire Detection - Multi-Confidence Test")
    print("=" * 70)
    print(f"Video: {video_path}\n")
    
    # Test different confidence levels
    confidence_levels = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25]
    
    model = YOLO('runs/detect/train/weights/best.pt')
    
    print("Testing multiple confidence levels...\n")
    print("-" * 70)
    
    results_summary = []
    
    for conf in confidence_levels:
        print(f"\n🔍 Testing confidence = {conf}")
        print("-" * 70)
        
        try:
            # Run detection
            results = model.predict(
                source=video_path,
                conf=conf,
                save=True,
                verbose=False,  # Less output
                project='confidence_tests',
                name=f'conf_{str(conf).replace(".", "_")}'
            )
            
            # Count detections
            total_fire = 0
            total_smoke = 0
            frames_with_detection = 0
            
            for result in results:
                if result.boxes is not None and len(result.boxes) > 0:
                    frames_with_detection += 1
                    for box in result.boxes:
                        class_id = int(box.cls[0])
                        # Assuming: 0=fire, 1=smoke (check your model's class mapping)
                        if class_id == 0:
                            total_fire += 1
                        elif class_id == 1:
                            total_smoke += 1
            
            print(f"✅ Fire detections: {total_fire}")
            print(f"✅ Smoke detections: {total_smoke}")
            print(f"✅ Frames with detections: {frames_with_detection}/{len(results)}")
            
            results_summary.append({
                'confidence': conf,
                'fire': total_fire,
                'smoke': total_smoke,
                'frames': frames_with_detection,
                'total_frames': len(results)
            })
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
    
    # Show summary
    print("\n" + "=" * 70)
    print("📊 SUMMARY - All Confidence Levels")
    print("=" * 70)
    print(f"{'Confidence':<12} {'Fire':<8} {'Smoke':<8} {'Frames':<15} {'Recommendation':<20}")
    print("-" * 70)
    
    for r in results_summary:
        fire_count = r['fire']
        smoke_count = r['smoke']
        frame_count = r['frames']
        total = r['total_frames']
        percentage = (frame_count / total * 100) if total > 0 else 0
        
        # Recommendation
        if fire_count > 0 or smoke_count > 0:
            if percentage > 80:
                recommendation = "⚠️ Maybe too sensitive"
            elif percentage > 20:
                recommendation = "✅ GOOD"
            else:
                recommendation = "👍 OK"
        else:
            recommendation = "❌ No detections"
        
        print(f"{r['confidence']:<12.2f} {fire_count:<8} {smoke_count:<8} {frame_count}/{total} ({percentage:.1f}%){' ':<5} {recommendation}")
    
    print("\n" + "=" * 70)
    
    # Recommend best confidence
    best_conf = None
    for r in results_summary:
        if r['fire'] > 0 or r['smoke'] > 0:
            percentage = (r['frames'] / r['total_frames'] * 100)
            if 10 <= percentage <= 80:  # Sweet spot
                best_conf = r['confidence']
                break
    
    if best_conf is None:
        # No good match, find first with detections
        for r in results_summary:
            if r['fire'] > 0 or r['smoke'] > 0:
                best_conf = r['confidence']
                break
    
    if best_conf:
        print(f"💡 RECOMMENDED CONFIDENCE: {best_conf}")
        print(f"   Use this in your run_detection.py: CONFIDENCE = {best_conf}")
        print(f"   Or run: yolo task=detect mode=predict model=runs/detect/train/weights/best.pt conf={best_conf} source={video_path} save=True")
    else:
        print("⚠️  WARNING: No fire/smoke detected at any confidence level!")
        print("   This video may not contain fire/smoke, or the model needs retraining.")
    
    print("\n📁 Results saved in: confidence_tests/")
    print("   Review the output videos to verify detections.\n")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        # Default to the video in run_detection.py
        video_path = input("\nEnter video path (or press Enter for 'example_2.mp4'): ").strip()
        if not video_path:
            video_path = 'example_2.mp4'
    
    if not os.path.exists(video_path):
        print(f"❌ Error: Video file '{video_path}' not found!")
        print(f"   Make sure the file exists in the current directory.")
        exit(1)
    
    test_multiple_confidence_levels(video_path)
    
    input("\nPress Enter to exit...")
