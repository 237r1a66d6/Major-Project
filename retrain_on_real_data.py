"""
Retrain model using uploaded images to improve accuracy
This allows users to manually label their uploads and retrain
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import shutil

from models import create_model

def collect_uploaded_images():
    """Collect images from uploads folder and let user label them"""
    uploads_dir = Path('uploads')
    
    if not uploads_dir.exists():
        print("No uploads folder found!")
        return [], []
    
    images = list(uploads_dir.glob('*.jpg')) + list(uploads_dir.glob('*.png'))
    
    if len(images) == 0:
        print("No images found in uploads folder!")
        return [], []
    
    print(f"\nFound {len(images)} uploaded images")
    print("Please label each image:")
    print("  0 = Normal")
    print("  1 = Pharyngitis")
    print("  s = Skip this image\n")
    
    labeled_images = []
    labels = []
    
    for img_path in images:
        print(f"\nImage: {img_path.name}")
        # Try to display or describe the image
        try:
            img = Image.open(img_path)
            print(f"Size: {img.size}, Mode: {img.mode}")
        except:
            pass
        
        while True:
            label_input = input("Label (0/1/s): ").strip().lower()
            if label_input == 's':
                break
            elif label_input in ['0', '1']:
                labeled_images.append(str(img_path))
                labels.append(int(label_input))
                break
            else:
                print("Invalid input. Please enter 0, 1, or s")
    
    return labeled_images, labels

def manual_label_setup():
    """Setup manual labeling with instructions"""
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║          Manual Image Labeling for Training                 ║
    ╚══════════════════════════════════════════════════════════════╝
    
    Since we don't have access to the Kaggle dataset, we'll use
    the images you've uploaded to train the model.
    
    📋 Steps:
    1. I'll show you each image from the uploads folder
    2. You label it as Normal (0) or Pharyngitis (1)
    3. Once we have enough labels, we'll retrain the model
    4. The model will learn from REAL medical images!
    
    Minimum recommended: 10 images of each class
    """)
    
    input("Press Enter to start labeling...")
    
    image_paths, labels = collect_uploaded_images()
    
    if len(image_paths) < 5:
        print(f"\n⚠️  Only {len(image_paths)} images labeled.")
        print("For better accuracy, please label more images.")
        return None, None
    
    # Save labels
    labels_data = {
        'images': image_paths,
        'labels': labels
    }
    
    with open('labeled_data.json', 'w') as f:
        json.dump(labels_data, f, indent=2)
    
    print(f"\n✓ Labeled {len(image_paths)} images")
    print(f"  Normal: {labels.count(0)}")
    print(f"  Pharyngitis: {labels.count(1)}")
    
    return image_paths, labels

# For now, let me create a simple instruction file instead
if __name__ == '__main__':
    print("""
    To get ACCURATE results, you need the real pharyngitis dataset.
    
    📥 Download Real Dataset:
    ══════════════════════════════════════════════════════════════
    
    1. Go to: https://www.kaggle.com/datasets/bebeaa/pharyngitis-images-dataset
    
    2. Click "Download" (you'll need a free Kaggle account)
    
    3. Extract the downloaded ZIP file
    
    4. Copy the extracted folders to: data/raw/
       Should have structure like:
       data/raw/
         ├── normal/
         │   └── (images of healthy throats)
         └── pharyngitis/
             └── (images of infected throats)
    
    5. Run: python quick_train.py
    
    This will train the model on REAL medical images!
    
    ══════════════════════════════════════════════════════════════
    
    Alternatively, you can manually organize the uploaded images:
    
    1. Create folders: data/raw/normal and data/raw/pharyngitis
    2. Move your uploaded images to the correct folders
    3. Run: python quick_train.py
    """)
