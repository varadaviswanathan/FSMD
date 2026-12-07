#!/usr/bin/env python3
"""
INTEGRATED FIRE ANALYSIS SYSTEM
Combines fire detection (YOLO) + material classification (ResNet)
"""

import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from ultralytics import YOLO
import numpy as np
import argparse
from pathlib import Path
from PIL import Image

class MaterialClassifier:
    """ResNet-based material classifier"""
    
    def __init__(self, model_path, device='auto'):
        """Initialize material classifier"""
        self.device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available() else 'cpu')
        
        # Fire class names
        self.class_names = {
            0: 'Class A (Wood/Paper/Fabric)',
            1: 'Class B (Flammable Liquids)',
            2: 'Class C (Electrical)',
            3: 'Class D (Combustible Metals)',
            4: 'Class K (Cooking Oils/Grease)'
        }
        
        # Build model
        self.model = models.resnet18(pretrained=False)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, 5)  # 5 classes
        
        # Load weights
        if Path(model_path).exists():
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
        else:
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def predict(self, image):
        """
        Predict fire class from image
        
        Args:
            image: numpy array (BGR format from OpenCV)
            
        Returns:
            class_id, class_name, confidence
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(image_rgb)
        
        # Transform
        input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        class_id = predicted.item()
        class_name = self.class_names[class_id]
        conf = confidence.item()
        
        return class_id, class_name, conf


class IntegratedFireAnalysis:
    """Complete fire analysis system"""
    
    def __init__(self, fire_model_path, material_model_path=None):
        """Initialize the integrated system"""
        
        print("="*70)
        print("INITIALIZING INTEGRATED FIRE ANALYSIS SYSTEM")
        print("="*70)
        
        # Load fire detector
        print("📦 Loading fire/smoke detector...")
        print(f"   Model: {fire_model_path}")
        self.fire_detector = YOLO(fire_model_path)
        print("   ✅ Fire detector loaded")
        
        # Load material classifier if provided
        self.material_classifier = None
        if material_model_path and Path(material_model_path).exists():
            print("📦 Loading material classifier...")
            print(f"   Model: {material_model_path}")
            try:
                self.material_classifier = MaterialClassifier(material_model_path)
                print("   ✅ Material classifier loaded")
            except Exception as e:
                print(f"   ⚠️  Failed to load material classifier: {e}")
                print("   Running in detection-only mode")
        else:
            print("⚠️  Material classifier not available")
            print("   Running in detection-only mode")
        
        print("="*70)
        print("✅ SYSTEM READY")
        print("="*70)
    
    def get_safety_recommendations(self, fire_class=None):
        """Get safety recommendations based on fire class"""
        
        recommendations = {
            'Class A (Wood/Paper/Fabric)': {
                'extinguisher': 'Water, foam, or multipurpose dry chemical',
                'danger': 'Can spread quickly through materials',
                'action': 'Cool burning material with water or smother with foam'
            },
            'Class B (Flammable Liquids)': {
                'extinguisher': 'CO2, dry chemical, or foam (NEVER use water)',
                'danger': 'Water can spread fire - extreme caution',
                'action': 'Smother flames by cutting off oxygen supply'
            },
            'Class C (Electrical)': {
                'extinguisher': 'CO2 or dry chemical (NEVER use water)',
                'danger': 'Electrical shock hazard - do not use water',
                'action': 'Cut power source if safe, use non-conductive extinguisher'
            },
            'Class D (Combustible Metals)': {
                'extinguisher': 'Specialized dry powder agents only',
                'danger': 'EXTREME - can react violently with water',
                'action': 'Call professionals immediately, use special metal fire extinguisher'
            },
            'Class K (Cooking Oils/Grease)': {
                'extinguisher': 'Wet chemical or Class K extinguisher',
                'danger': 'NEVER use water - will cause explosive splatter',
                'action': 'Cover pan if small, use wet chemical extinguisher'
            }
        }
        
        if fire_class and fire_class in recommendations:
            return recommendations[fire_class]
        else:
            return {
                'extinguisher': 'Multipurpose ABC extinguisher',
                'danger': 'Unknown fire type - exercise caution',
                'action': 'Evacuate if unsure, call fire department'
            }
    
    def analyze_frame(self, frame):
        """
        Analyze a single frame for fire/smoke and classify material
        
        Returns:
            annotated_frame, detections, classifications
        """
        # Fire detection
        results = self.fire_detector(frame, verbose=False)
        
        detections = []
        classifications = []
        annotated_frame = frame.copy()
        
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                
                # Store detection
                detections.append({
                    'bbox': (x1, y1, x2, y2),
                    'confidence': confidence,
                    'class': class_name
                })
                
                # Classify material if classifier available
                material_class = None
                material_conf = 0.0
                
                if self.material_classifier and class_name.lower() in ['fire', 'smoke']:
                    # Crop fire region
                    fire_region = frame[y1:y2, x1:x2]
                    
                    if fire_region.size > 0:
                        try:
                            _, material_class, material_conf = self.material_classifier.predict(fire_region)
                            classifications.append({
                                'material': material_class,
                                'confidence': material_conf,
                                'bbox': (x1, y1, x2, y2)
                            })
                        except Exception as e:
                            print(f"   Classification error: {e}")
                
                # Draw detection box
                color = (0, 0, 255) if class_name.lower() == 'fire' else (0, 255, 255)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                
                # Create label
                label = f"{class_name}: {confidence:.2f}"
                if material_class:
                    label += f"\n{material_class} ({material_conf:.2f})"
                
                # Draw label background
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated_frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
                
                # Draw label text
                y_text = y1 - 5
                for line in label.split('\n'):
                    cv2.putText(annotated_frame, line, (x1, y_text), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    y_text += 15
        
        return annotated_frame, detections, classifications
    
    def process_video(self, video_path, output_path=None):
        """Process video file"""
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ Error: Could not open video: {video_path}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Video writer
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"🎥 Processing video... (Press 'q' to quit)")
        
        frame_count = 0
        fire_detected_count = 0
        material_stats = {}
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Analyze frame
            annotated_frame, detections, classifications = self.analyze_frame(frame)
            
            # Update statistics
            if detections:
                fire_detected_count += 1
            
            for classification in classifications:
                material = classification['material']
                material_stats[material] = material_stats.get(material, 0) + 1
            
            # Show progress
            if frame_count % 60 == 0:
                print(f"Processed {frame_count}/{total_frames} frames...", end='\r')
            
            # Display frame
            cv2.imshow('Fire Analysis', annotated_frame)
            
            # Write frame
            if writer:
                writer.write(annotated_frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        # Final report
        print("\n\n" + "="*70)
        print("📊 ANALYSIS SUMMARY")
        print("="*70)
        print(f"✅ Video processing complete")
        print(f"   Total frames: {frame_count}")
        print(f"   Fire detected in: {fire_detected_count} frames")
        
        if material_stats:
            print(f"\n🔥 Material Classification Results:")
            for material, count in sorted(material_stats.items(), key=lambda x: x[1], reverse=True):
                print(f"   {material}: {count} detections")
                
                # Show recommendations for most common type
                if count == max(material_stats.values()):
                    print(f"\n⚠️  PRIMARY FIRE TYPE: {material}")
                    recommendations = self.get_safety_recommendations(material)
                    print(f"   🧯 Use: {recommendations['extinguisher']}")
                    print(f"   ⚠️  Danger: {recommendations['danger']}")
                    print(f"   ✅ Action: {recommendations['action']}")
        
        if output_path:
            print(f"\n💾 Annotated video saved to: {output_path}")
        
        print("="*70)
    
    def process_image(self, image_path):
        """Process single image"""
        
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"❌ Error: Could not load image: {image_path}")
            return
        
        print(f"🖼️  Processing image...")
        
        # Analyze
        annotated_frame, detections, classifications = self.analyze_frame(frame)
        
        # Display results
        print(f"\n📊 DETECTION RESULTS:")
        print(f"   Found {len(detections)} fire/smoke detections")
        
        if classifications:
            print(f"\n🔥 MATERIAL CLASSIFICATION:")
            for i, classification in enumerate(classifications, 1):
                material = classification['material']
                conf = classification['confidence']
                print(f"   {i}. {material} (confidence: {conf:.2%})")
                
                # Show recommendations
                recommendations = self.get_safety_recommendations(material)
                print(f"      🧯 Extinguisher: {recommendations['extinguisher']}")
                print(f"      ⚠️  Warning: {recommendations['danger']}")
        
        # Show image
        cv2.imshow('Fire Analysis', annotated_frame)
        print(f"\n👁️  Displaying result... (press any key to close)")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Integrated Fire Analysis System')
    parser.add_argument('--fire-model', type=str, required=True,
                       help='Path to YOLO fire detection model')
    parser.add_argument('--material-model', type=str, default=None,
                       help='Path to material classification model (optional)')
    parser.add_argument('--image', type=str, help='Path to input image')
    parser.add_argument('--video', type=str, help='Path to input video')
    parser.add_argument('--source', type=int, help='Webcam source (0 for default)')
    parser.add_argument('--output', type=str, help='Path to save output video')
    
    args = parser.parse_args()
    
    # Initialize system
    system = IntegratedFireAnalysis(args.fire_model, args.material_model)
    
    # Process input
    if args.image:
        system.process_image(args.image)
    elif args.video:
        system.process_video(args.video, args.output)
    elif args.source is not None:
        system.process_video(args.source, args.output)
    else:
        print("❌ Error: Please specify --image, --video, or --source")


if __name__ == '__main__':
    main()