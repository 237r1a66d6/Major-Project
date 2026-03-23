"""
Dataset Organization Script
This script properly organizes pharyngitis and normal mouth images into the correct structure.
"""

import os
import yaml
import shutil
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from PIL import Image
import cv2
import numpy as np

class DatasetOrganizer:
    """Organize dataset with proper labeling for pharyngitis detection"""
    
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_dir = Path(self.config['dataset']['data_dir'])
        self.processed_dir = Path(self.config['dataset']['processed_dir'])
        self.image_size = tuple(self.config['image']['size'])
        
    def organize_pharyngitis_dataset(self):
        """
        Organize the Pharyngitis_dataset where:
        - 'no' folder contains NORMAL images (healthy mouths)
        - 'phar' folder contains PHARYNGITIS images (infected mouths)
        """
        print("=" * 60)
        print("ORGANIZING PHARYNGITIS DATASET")
        print("=" * 60)
        
        # Source paths
        pharyngitis_base = Path("data/normal/Pharyngitis_dataset")
        train_no = pharyngitis_base / "train" / "no"
        train_phar = pharyngitis_base / "train" / "phar"
        test_no = pharyngitis_base / "test" / "no" if (pharyngitis_base / "test" / "no").exists() else None
        test_phar = pharyngitis_base / "test" / "phar" if (pharyngitis_base / "test" / "phar").exists() else None
        
        # Collect all images with correct labels
        all_images = []
        
        # NORMAL images from 'no' folder
        print("\n📁 Collecting NORMAL images from 'no' folder...")
        if train_no.exists():
            normal_images = list(train_no.glob('*'))
            normal_images = [img for img in normal_images if img.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']]
            for img_path in normal_images:
                all_images.append({
                    'path': img_path,
                    'label': 0,  # 0 = Normal
                    'label_name': 'normal'
                })
            print(f"   Found {len(normal_images)} NORMAL images")
        
        if test_no and test_no.exists():
            test_normal_images = list(test_no.glob('*'))
            test_normal_images = [img for img in test_normal_images if img.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']]
            for img_path in test_normal_images:
                all_images.append({
                    'path': img_path,
                    'label': 0,  # 0 = Normal
                    'label_name': 'normal'
                })
            print(f"   Found {len(test_normal_images)} NORMAL test images")
        
        # PHARYNGITIS images from 'phar' folder
        print("\n📁 Collecting PHARYNGITIS images from 'phar' folder...")
        if train_phar.exists():
            phar_images = list(train_phar.glob('*'))
            phar_images = [img for img in phar_images if img.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']]
            for img_path in phar_images:
                all_images.append({
                    'path': img_path,
                    'label': 1,  # 1 = Pharyngitis
                    'label_name': 'pharyngitis'
                })
            print(f"   Found {len(phar_images)} PHARYNGITIS images")
        
        if test_phar and test_phar.exists():
            test_phar_images = list(test_phar.glob('*'))
            test_phar_images = [img for img in test_phar_images if img.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']]
            for img_path in test_phar_images:
                all_images.append({
                    'path': img_path,
                    'label': 1,  # 1 = Pharyngitis
                    'label_name': 'pharyngitis'
                })
            print(f"   Found {len(test_phar_images)} PHARYNGITIS test images")
        
        print(f"\n📊 Total images collected: {len(all_images)}")
        normal_count = sum(1 for img in all_images if img['label'] == 0)
        phar_count = sum(1 for img in all_images if img['label'] == 1)
        print(f"   - NORMAL: {normal_count} images")
        print(f"   - PHARYNGITIS: {phar_count} images")
        
        return all_images
    
    def split_and_organize(self, all_images):
        """Split images into train/val/test and organize into processed folder"""
        print("\n" + "=" * 60)
        print("SPLITTING DATASET")
        print("=" * 60)
        
        # Extract paths and labels
        image_paths = [img['path'] for img in all_images]
        labels = [img['label'] for img in all_images]
        
        # First split: train and temp (val + test)
        train_split = self.config['dataset']['train_split']
        val_split = self.config['dataset']['val_split']
        test_split = self.config['dataset']['test_split']
        
        train_paths, temp_paths, train_labels, temp_labels = train_test_split(
            image_paths, labels,
            train_size=train_split,
            stratify=labels,
            random_state=42
        )
        
        # Second split: validation and test
        val_size = val_split / (val_split + test_split)
        val_paths, test_paths, val_labels, test_labels = train_test_split(
            temp_paths, temp_labels,
            train_size=val_size,
            stratify=temp_labels,
            random_state=42
        )
        
        print(f"\n✓ Dataset split completed:")
        print(f"   - Train: {len(train_paths)} images")
        print(f"   - Validation: {len(val_paths)} images")
        print(f"   - Test: {len(test_paths)} images")
        
        # Organize into processed directory
        splits = {
            'train': (train_paths, train_labels),
            'val': (val_paths, val_labels),
            'test': (test_paths, test_labels)
        }
        
        print("\n" + "=" * 60)
        print("ORGANIZING INTO PROCESSED DIRECTORY")
        print("=" * 60)
        
        for split_name, (paths, labels) in splits.items():
            print(f"\n📂 Processing {split_name} set...")
            
            # Create directories
            normal_dir = self.processed_dir / split_name / 'normal'
            phar_dir = self.processed_dir / split_name / 'pharyngitis'
            normal_dir.mkdir(parents=True, exist_ok=True)
            phar_dir.mkdir(parents=True, exist_ok=True)
            
            # Copy and preprocess images
            for img_path, label in tqdm(zip(paths, labels), total=len(paths), desc=f"  {split_name}"):
                # Determine destination directory
                dest_dir = normal_dir if label == 0 else phar_dir
                
                # Create new filename
                filename = img_path.name
                dest_path = dest_dir / filename
                
                # Handle duplicate filenames
                counter = 1
                while dest_path.exists():
                    name_parts = filename.rsplit('.', 1)
                    dest_path = dest_dir / f"{name_parts[0]}_{counter}.{name_parts[1]}"
                    counter += 1
                
                # Preprocess and save image
                try:
                    self.preprocess_and_save_image(str(img_path), str(dest_path))
                except Exception as e:
                    print(f"   ⚠ Error processing {img_path.name}: {e}")
            
            # Print statistics
            normal_count = len(list(normal_dir.glob('*')))
            phar_count = len(list(phar_dir.glob('*')))
            print(f"   ✓ {split_name} completed: {normal_count} normal, {phar_count} pharyngitis")
    
    def preprocess_and_save_image(self, source_path, dest_path):
        """Preprocess image and save to destination"""
        # Read image
        image = cv2.imread(source_path)
        if image is None:
            raise ValueError(f"Could not read image: {source_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize
        image = cv2.resize(image, self.image_size, interpolation=cv2.INTER_LANCZOS4)
        
        # Apply CLAHE for better contrast
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # Save using PIL
        Image.fromarray(image).save(dest_path, quality=95)
    
    def verify_organization(self):
        """Verify the organized dataset"""
        print("\n" + "=" * 60)
        print("VERIFICATION")
        print("=" * 60)
        
        for split in ['train', 'val', 'test']:
            split_dir = self.processed_dir / split
            if not split_dir.exists():
                print(f"⚠ {split} directory does not exist!")
                continue
            
            normal_dir = split_dir / 'normal'
            phar_dir = split_dir / 'pharyngitis'
            
            normal_count = len(list(normal_dir.glob('*'))) if normal_dir.exists() else 0
            phar_count = len(list(phar_dir.glob('*'))) if phar_dir.exists() else 0
            
            print(f"\n{split.upper()}: {normal_count + phar_count} total images")
            print(f"   - Normal: {normal_count}")
            print(f"   - Pharyngitis: {phar_count}")
            if normal_count + phar_count > 0:
                phar_percentage = (phar_count / (normal_count + phar_count)) * 100
                print(f"   - Pharyngitis ratio: {phar_percentage:.1f}%")
    
    def run(self):
        """Run the complete organization process"""
        print("\n🚀 Starting Dataset Organization")
        print("This will organize images into train/val/test splits with correct labels")
        print("   - NORMAL images (healthy mouths) → label 0")
        print("   - PHARYNGITIS images (infected mouths) → label 1\n")
        
        # Collect all images with correct labels
Pharyngitis
        all_images = self.organize_pharyngitis_dataset()
        
        if len(all_images) == 0:
            print("\n❌ No images found! Please check the data directory.")
            return
        
        # Clear processed directory
        if self.processed_dir.exists():
            print(f"\n🗑️  Clearing existing processed directory...")
            shutil.rmtree(self.processed_dir)
        
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # Split and organize
        self.split_and_organize(all_images)
        
        # Verify
        self.verify_organization()
        
        print("\n" + "=" * 60)
        print("✅ DATASET ORGANIZATION COMPLETE!")
        print("=" * 60)
        print("\nYou can now train the model using:")
        print("   python train.py")

if __name__ == "__main__":
    organizer = DatasetOrganizer()
    organizer.run()
