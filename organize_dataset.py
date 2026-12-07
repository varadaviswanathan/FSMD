#!/usr/bin/env python3
"""
Dataset Organization Script
Organizes downloaded images into train/val splits
"""

import os
import shutil
from pathlib import Path
import random

def organize_dataset(raw_dir='material_classifier/datasets/raw', 
                     output_dir='material_classifier/datasets',
                     train_ratio=0.8):
    """
    Organize raw downloaded images into train/val splits
    
    Args:
        raw_dir: Directory with raw downloaded images
        output_dir: Output directory for organized dataset
        train_ratio: Ratio of images to use for training (default 0.8 = 80%)
    """
    
    print("="*70)
    print("📁 ORGANIZING DATASET")
    print("="*70)
    
    raw_path = Path(raw_dir)
    output_path = Path(output_dir)
    
    # Check if raw directory exists
    if not raw_path.exists():
        print(f"\n❌ Error: Raw directory not found: {raw_dir}")
        print("   Please run ultra_fast_downloader.py first!")
        return
    
    # Fire classes
    classes = ['class_a', 'class_b', 'class_c', 'class_d', 'class_k']
    
    # Create train/val directories
    train_dir = output_path / 'train'
    val_dir = output_path / 'val'
    
    for fire_class in classes:
        (train_dir / fire_class).mkdir(parents=True, exist_ok=True)
        (val_dir / fire_class).mkdir(parents=True, exist_ok=True)
    
    print("\n📊 Processing classes...")
    print("-" * 70)
    
    total_train = 0
    total_val = 0
    
    # Process each class
    for fire_class in classes:
        class_raw_dir = raw_path / fire_class
        
        if not class_raw_dir.exists():
            print(f"⚠️  {fire_class}: No images found (skipping)")
            continue
        
        # Get all image files
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            image_files.extend(list(class_raw_dir.glob(ext)))
        
        if not image_files:
            print(f"⚠️  {fire_class}: No images found (skipping)")
            continue
        
        # Shuffle for random split
        random.shuffle(image_files)
        
        # Calculate split
        num_images = len(image_files)
        num_train = int(num_images * train_ratio)
        num_val = num_images - num_train
        
        # Split files
        train_files = image_files[:num_train]
        val_files = image_files[num_train:]
        
        # Copy files to train directory
        for i, img_file in enumerate(train_files):
            dest = train_dir / fire_class / f"{fire_class}_train_{i:04d}{img_file.suffix}"
            shutil.copy2(img_file, dest)
        
        # Copy files to val directory
        for i, img_file in enumerate(val_files):
            dest = val_dir / fire_class / f"{fire_class}_val_{i:04d}{img_file.suffix}"
            shutil.copy2(img_file, dest)
        
        total_train += num_train
        total_val += num_val
        
        status = "✅" if num_images >= 50 else "⚠️"
        print(f"{status} {fire_class}: {num_images:3d} images ({num_train} train, {num_val} val)")
    
    # Summary
    print("-" * 70)
    print(f"📊 TOTAL: {total_train + total_val} images")
    print(f"   Training:   {total_train} images ({train_ratio*100:.0f}%)")
    print(f"   Validation: {total_val} images ({(1-train_ratio)*100:.0f}%)")
    
    # Check if enough data
    print("\n" + "="*70)
    if total_train + total_val >= 300:
        print("✅ DATASET READY FOR TRAINING!")
        print("="*70)
        print("\n📋 NEXT STEP:")
        print("""
Run the training script:

    python train_classifier.py --data material_classifier/datasets --epochs 30

Training time: 1-2 hours (GPU) or 4-6 hours (CPU)
""")
    elif total_train + total_val >= 150:
        print("⚠️  DATASET USABLE BUT SMALL")
        print("="*70)
        print("\nYou can train with this dataset, but more images recommended.")
        print("Consider downloading more images for better accuracy.")
        print("\n📋 To continue anyway:")
        print("""
    python train_classifier.py --data material_classifier/datasets --epochs 30
""")
    else:
        print("❌ NOT ENOUGH IMAGES")
        print("="*70)
        print(f"\nYou have {total_train + total_val} images, need at least 150-200.")
        print("\n📋 Options:")
        print("1. Run ultra_fast_downloader.py again with API keys")
        print("2. Manually download more images")
        print("3. Try different search queries")


def main():
    """Main function"""
    
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║                    📁 DATASET ORGANIZER 📁                           ║
║                                                                      ║
║     Organizes downloaded images into train/validation splits        ║
╚══════════════════════════════════════════════════════════════════════╝
""")
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Organize with default settings (80% train, 20% val)
    organize_dataset(
        raw_dir='material_classifier/datasets/raw',
        output_dir='material_classifier/datasets',
        train_ratio=0.8
    )
    
    print("\n" + "="*70)
    print("✅ ORGANIZATION COMPLETE!")
    print("="*70)


if __name__ == '__main__':
    main()
