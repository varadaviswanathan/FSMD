from ultralytics import YOLO
import cv2
import os
import numpy as np

def detect_gas_cylinder_context(frame, fire_box, frame_width, frame_height):
    """
    Heuristic: Look for a RED CYLINDRICAL object typically found below or overlapping the fire.
    Returns: True if a probable gas cylinder is found.
    """
    x1, y1, x2, y2 = fire_box
    
    # 1. Define Search Region (ROI)
    # Look slightly above, but mostly BELOW the fire (where the fuel source is)
    search_x1 = max(0, x1 - 50)
    search_x2 = min(frame_width, x2 + 50)
    search_y1 = max(0, y1 - 20)      
    search_y2 = min(frame_height, y2 + 300) # Look deep below the fire bounding box
    
    roi = frame[search_y1:search_y2, search_x1:search_x2]
    if roi.size == 0: return False
    
    # 2. Color Analysis (Looking for LPG Red/Maroon)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    # Red has two ranges in HSV (0-10 and 170-180)
    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 70, 50])
    upper_red2 = np.array([180, 255, 255])
    
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = mask1 + mask2
    
    # Clean up noise
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # 3. Shape Analysis using Contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 500: # Threshold for object size (ignore small noise)
            x,y,w,h = cv2.boundingRect(cnt)
            aspect_ratio = float(w)/h
            
            # Cylinders are roughly vertical or square-ish (tall objects)
            # Aspect ratio check: 0.3 (tall) to 1.2 (square-ish)
            if 0.3 < aspect_ratio < 1.3:
                return True
                
    return False

def run_fire_smoke_detection(source, model_path='runs/detect/train/weights/best.pt', conf=0.1):
    """
    Run fire and smoke detection with a Color Balance Filter.
    Automatic detection of Fire, Burning Material, and Smoke.
    """

    # Load the model
    model = YOLO(model_path)
    
    # Open the video source
    is_webcam = (source == 0 or source == '0')
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print(f"Error: Could not open source {source}")
        return

    # Get video properties for saving
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create output directory
    output_dir = 'output/detection_results'
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, 'result_with_filter.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"Processing video ...")
    print(f"   Source: {source} ({total_frames} frames total)")
    print(f"   Filter: Smart Confidence Shield Active")
    
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Run inference
        results = model.predict(source=frame, conf=0.05, verbose=False) # Use lower internal conf
        
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    c = int(box.cls[0])
                    cf = float(box.conf[0])
                    xyxy = box.xyxy[0].cpu().numpy().astype(int)
                    
                    x1, y1, x2, y2 = xyxy
                    # Clamp coordinates
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width-1, x2), min(height-1, y2)
                    
                    label = model.names[c]
                    if c == 1:
                        label = "Burning Material"
                    
                    is_valid = True
                    if c == 0 or c == 1: # Fire or Burning Material class
                        roi = frame[y1:y2, x1:x2]
                        if roi.size > 0:
                            avg_color = cv2.mean(roi)[:3] # BGR
                            b, g, r_val = avg_color
                            r_val = max(r_val, 1.0)
                            
                            rb_ratio = r_val / (max(b, 1.0))
                            rg_ratio = r_val / (max(g, 1.0))
                            max_val = max(r_val, g, b)
                            
                            # Texture check for Fire (Fire is turbulent)
                            (mean, std_dev) = cv2.meanStdDev(roi)
                            texture_score = np.mean(std_dev)
                            
                            sunlight_score = 0.0
                            
                            # Sunlight is balanced (White) or Yellow (R~G) and often smooth
                            # UPDATED: Relaxed threshold to allow Yellow fire (R/B ~1.3, R/G ~1.2)
                            # Only penalize if it's VERY balanced (White/Grey sunlight)
                            if rb_ratio < 1.15 and rg_ratio < 1.1:
                                sunlight_score += 0.3
                                if max_val > 240: sunlight_score += 0.5 # Extremely bright white
                            
                            if texture_score < 20: sunlight_score += 0.3 # Smooth
                            
                            # Capping
                            sunlight_score = min(sunlight_score, 1.0)
                            
                            dynamic_thresh = conf + (sunlight_score * 0.5)
                            
                            # DEBUG PRINT
                            if cf > conf: # Only print for meaningful detections
                                status = "✅ KEPT" if cf >= dynamic_thresh else "❌ DROPPED"
                                print(f"   [Frame {frame_count}] {label}: Conf={cf:.2f}, R/B={rb_ratio:.1f}, R/G={rg_ratio:.1f}, Texture={texture_score:.1f} -> Filter Score={sunlight_score:.1f} (Thresh {dynamic_thresh:.2f}) {status}")

                            if cf < dynamic_thresh:
                                is_valid = False

                    else: # Smoke class (c == 2)
                        # Fog Analysis
                        roi = frame[y1:y2, x1:x2]
                        if roi.size > 0:
                            (mean, std_dev) = cv2.meanStdDev(roi)
                            texture_score = np.mean(std_dev)
                            avg_val = np.mean(mean) # Brightness

                            fog_score = 0.0
                            
                            # 1. Uniformity Check: Fog is very smooth
                            # Increased threshold: Fog can have some noise, so catch more.
                            if texture_score < 20: 
                                fog_score += 0.5
                            elif texture_score < 35:
                                fog_score += 0.3
                                
                            # 2. Brightness Check: Fog is often bright white/grey
                            if avg_val > 170:
                                fog_score += 0.2
                                
                            # 3. Size/Shape Check: Fog often covers full width (Horizon) or is very wide
                            box_w = x2 - x1
                            box_h = y2 - y1
                            aspect_ratio = box_w / (box_h + 1e-6)
                            
                            if box_w > width * 0.6: # If it's 60% of the screen width
                                fog_score += 0.5
                            if aspect_ratio > 1.3: # Often fog is wide clouds
                                fog_score += 0.2

                            # 4. Saturation Check: Fog is very unsaturated (grey/white)
                            b, g, r_v = cv2.mean(roi)[:3]
                            saturation = max(b, g, r_v) - min(b, g, r_v)
                            if saturation < 25: # Very low color (grey)
                                fog_score += 0.3

                            # Max penalty
                            fog_score = min(fog_score, 1.0)
                            
                            # Require MUCH higher confidence if it looks like fog
                            # If fog_score is 1.0 (definitely fog), we add 0.8 to conf -> nearly impossible to detect
                            dynamic_thresh = conf + (fog_score * 0.8)
                            
                            if cf < dynamic_thresh:
                                is_valid = False

                    if is_valid:
                        # Draw box
                        if c == 1: # Burning Material
                            label = "Burning Material"
                            color = (0, 140, 255) # Orange
                            text_color = (255, 255, 255)
                        
                        elif c == 0: # Fire
                            # Check Context for Gas Cylinder
                            is_gas_cylinder = detect_gas_cylinder_context(frame, (x1,y1,x2,y2), width, height)
                            
                            if is_gas_cylinder:
                                label = "Fire (Gas Cylinder)"
                                color = (0, 0, 255) # Red (Class B)
                                text_color = (255, 255, 255)
                            else:
                                label = "Fire"
                                color = (0, 0, 255) # Red
                                text_color = (255, 255, 255)
                                
                        else: # Smoke
                            label = "Smoke"
                            color = (128, 128, 128) # Grey
                            text_color = (255, 255, 255)

                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        
                        text = f"{label} {cf:.2f}"
                        (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                        text_y = y1 - 10
                        if text_y < text_height:
                            text_y = y1 + text_height + 10
                        
                        cv2.rectangle(frame, (x1, text_y - text_height - 5), (x1 + text_width, text_y + baseline), color, -1)
                        cv2.putText(frame, text, (x1, text_y), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)

        out.write(frame)
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"   Processed {frame_count}/{total_frames} frames...")

    cap.release()
    out.release()
    print(f"\n✅ Done! Results saved to: {output_path}")

if __name__ == "__main__":
    # ============================================
    # 🎬 VIDEO SOURCE
    # ============================================
    VIDEO_PATH = 'cylinder.mp4'  
    
    # CONFIDENCE THRESHOLD
    # Base confidence of 0.15 for real fires.
    # The smart filter will protect against sunlight.
    CONFIDENCE = 0.15
    
    run_fire_smoke_detection(source=VIDEO_PATH, conf=CONFIDENCE)
