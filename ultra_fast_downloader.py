"""
ULTRA-FAST IMAGE DOWNLOADER
Downloads fire images automatically from free sources
Run time: 15-30 minutes to get 300+ images
"""

import os
import requests
from pathlib import Path
import time
import random

class FastFireImageDownloader:
    """Ultra-fast automated fire image downloader"""
    
    def __init__(self, output_dir='material_classifier/datasets/raw'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Search queries optimized for each class
        self.search_queries = {
            'class_a': [
                'campfire wood burning',
                'bonfire flames',
                'house fire',
                'forest fire trees burning',
                'paper burning fire'
            ],
            'class_b': [
                'oil fire burning',
                'gasoline fire flames',
                'fuel spill fire',
                'petroleum fire',
                'liquid fire burning'
            ],
            'class_c': [
                'electrical fire sparks',
                'short circuit fire',
                'electrical panel fire',
                'wire fire burning',
                'circuit breaker fire'
            ],
            'class_d': [
                'magnesium fire white',
                'metal fire burning bright',
                'thermite reaction',
                'aluminum fire',
                'metal workshop fire'
            ],
            'class_k': [
                'cooking oil fire',
                'grease fire kitchen',
                'deep fryer fire',
                'pan fire stove',
                'kitchen grease fire'
            ]
        }
    
    def download_from_unsplash(self, max_per_class=40):
        """
        Download from Unsplash (free, no API key needed for small amounts)
        """
        print("="*70)
        print("📥 DOWNLOADING FROM UNSPLASH")
        print("="*70)
        
        base_url = "https://source.unsplash.com/800x600/"
        
        for fire_class, queries in self.search_queries.items():
            print(f"\n🔥 Downloading {fire_class}...")
            class_dir = self.output_dir / fire_class
            class_dir.mkdir(exist_ok=True)
            
            downloaded = 0
            for query in queries:
                images_per_query = max_per_class // len(queries)
                
                for i in range(images_per_query):
                    try:
                        # Unsplash random image by keyword
                        url = f"{base_url}?{query.replace(' ', ',')}"
                        response = requests.get(url, timeout=10)
                        
                        if response.status_code == 200:
                            filename = f"{fire_class}_unsplash_{downloaded:03d}.jpg"
                            filepath = class_dir / filename
                            
                            with open(filepath, 'wb') as f:
                                f.write(response.content)
                            
                            downloaded += 1
                            print(f"   Downloaded {downloaded}/{max_per_class}", end='\r')
                            
                            time.sleep(0.5)  # Be nice to the server
                        
                    except Exception as e:
                        continue
            
            print(f"\n   ✅ {fire_class}: {downloaded} images")
        
        print("\n✅ Unsplash download complete!")
    
    def download_from_pexels(self, api_key, max_per_class=50):
        """
        Download from Pexels (requires free API key)
        Get key at: https://www.pexels.com/api/
        """
        print("\n" + "="*70)
        print("📥 DOWNLOADING FROM PEXELS")
        print("="*70)
        
        if not api_key:
            print("⚠️  No API key provided. Get one free at: https://www.pexels.com/api/")
            return
        
        headers = {'Authorization': api_key}
        base_url = "https://api.pexels.com/v1/search"
        
        for fire_class, queries in self.search_queries.items():
            print(f"\n🔥 Downloading {fire_class}...")
            class_dir = self.output_dir / fire_class
            class_dir.mkdir(exist_ok=True)
            
            downloaded = 0
            
            for query in queries:
                try:
                    params = {
                        'query': query,
                        'per_page': 15,
                        'page': 1
                    }
                    
                    response = requests.get(base_url, headers=headers, params=params)
                    
                    if response.status_code == 200:
                        data = response.json()
                        photos = data.get('photos', [])
                        
                        for photo in photos:
                            img_url = photo['src']['medium']
                            img_response = requests.get(img_url)
                            
                            if img_response.status_code == 200:
                                filename = f"{fire_class}_pexels_{downloaded:03d}.jpg"
                                filepath = class_dir / filename
                                
                                with open(filepath, 'wb') as f:
                                    f.write(img_response.content)
                                
                                downloaded += 1
                                print(f"   Downloaded {downloaded}", end='\r')
                            
                            time.sleep(0.3)
                    
                    time.sleep(1)  # Rate limiting
                    
                except Exception as e:
                    print(f"   Error: {e}")
                    continue
            
            print(f"\n   ✅ {fire_class}: {downloaded} images")
        
        print("\n✅ Pexels download complete!")
    
    def download_from_pixabay(self, api_key, max_per_class=50):
        """
        Download from Pixabay (requires free API key)
        Get key at: https://pixabay.com/api/docs/
        """
        print("\n" + "="*70)
        print("📥 DOWNLOADING FROM PIXABAY")
        print("="*70)
        
        if not api_key:
            print("⚠️  No API key provided. Get one free at: https://pixabay.com/api/docs/")
            return
        
        base_url = "https://pixabay.com/api/"
        
        for fire_class, queries in self.search_queries.items():
            print(f"\n🔥 Downloading {fire_class}...")
            class_dir = self.output_dir / fire_class
            class_dir.mkdir(exist_ok=True)
            
            downloaded = 0
            
            for query in queries:
                try:
                    params = {
                        'key': api_key,
                        'q': query,
                        'image_type': 'photo',
                        'per_page': 20
                    }
                    
                    response = requests.get(base_url, params=params)
                    
                    if response.status_code == 200:
                        data = response.json()
                        hits = data.get('hits', [])
                        
                        for hit in hits:
                            img_url = hit['webformatURL']
                            img_response = requests.get(img_url)
                            
                            if img_response.status_code == 200:
                                filename = f"{fire_class}_pixabay_{downloaded:03d}.jpg"
                                filepath = class_dir / filename
                                
                                with open(filepath, 'wb') as f:
                                    f.write(img_response.content)
                                
                                downloaded += 1
                                print(f"   Downloaded {downloaded}", end='\r')
                            
                            time.sleep(0.2)
                    
                    time.sleep(1)
                    
                except Exception as e:
                    continue
            
            print(f"\n   ✅ {fire_class}: {downloaded} images")
        
        print("\n✅ Pixabay download complete!")
    
    def get_statistics(self):
        """Print download statistics"""
        print("\n" + "="*70)
        print("📊 DOWNLOAD STATISTICS")
        print("="*70)
        
        total = 0
        for fire_class in ['class_a', 'class_b', 'class_c', 'class_d', 'class_k']:
            class_dir = self.output_dir / fire_class
            
            if class_dir.exists():
                images = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png'))
                count = len(images)
                total += count
                
                status = "✅" if count >= 50 else "⚠️"
                print(f"{status} {fire_class}: {count:3d} images")
        
        print("-" * 70)
        print(f"TOTAL: {total} images")
        
        if total >= 300:
            print("\n✅ Great! You have enough images to start training!")
        elif total >= 150:
            print("\n⚠️  You can start training, but more images recommended")
        else:
            print("\n❌ Need more images. Try additional sources or manual collection")
        
        return total


def main():
    """
    Main function - run this to download images automatically
    """
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║              🚀 ULTRA-FAST IMAGE DOWNLOADER 🚀                       ║
║                                                                      ║
║          Download 300+ fire images in 15-30 minutes!                ║
╚══════════════════════════════════════════════════════════════════════╝

This script downloads images from free sources:
1. Unsplash (no API key needed - limited to ~40 per class)
2. Pexels (free API key - get at pexels.com/api)
3. Pixabay (free API key - get at pixabay.com/api/docs)

RECOMMENDATION: Use all 3 sources for best results!
""")
    
    downloader = FastFireImageDownloader()
    
    # Method 1: Unsplash (no API key needed)
    print("\n1️⃣  Download from Unsplash (no API key needed)?")
    if input("   (y/n): ").strip().lower() == 'y':
        downloader.download_from_unsplash(max_per_class=40)
    
    # Method 2: Pexels
    print("\n2️⃣  Download from Pexels?")
    print("   Get free API key at: https://www.pexels.com/api/")
    pexels_key = input("   Enter API key (or press Enter to skip): ").strip()
    if pexels_key:
        downloader.download_from_pexels(pexels_key, max_per_class=50)
    
    # Method 3: Pixabay
    print("\n3️⃣  Download from Pixabay?")
    print("   Get free API key at: https://pixabay.com/api/docs/")
    pixabay_key = input("   Enter API key (or press Enter to skip): ").strip()
    if pixabay_key:
        downloader.download_from_pixabay(pixabay_key, max_per_class=50)
    
    # Show statistics
    total = downloader.get_statistics()
    
    # Next steps
    print("\n" + "="*70)
    print("🎯 NEXT STEPS")
    print("="*70)
    
    if total >= 150:
        print("""
✅ You have enough images to start training!

1. Organize dataset:
   python organize_dataset.py

2. Train model (fast mode - 30 epochs):
   python train_classifier.py \\
       --data material_classifier/datasets \\
       --epochs 30 \\
       --batch 16

3. Test integrated system:
   python integrated_fire_analysis.py \\
       --fire-model yolov8n.pt \\
       --material-model material_classifier/results/.../best.pt \\
       --image test.jpg

Training time: 1-2 hours on GPU, 4-6 hours on CPU
""")
    else:
        print("""
⚠️  You need more images. Options:

1. Run this script again with API keys
2. Manually download from:
   - Google Images
   - Wikimedia Commons
   - Fire safety videos on YouTube

Target: 50+ images per class (300+ total minimum)
""")


if __name__ == '__main__':
    main()
