"""
Train model on Uvular Disease Dataset
Organizes the data and trains the model
"""

import os
import shutil
from pathlib import Path
import random
from tqdm import tqdm
import yaml

def organize_uvular_dataset():
    """Organize Uvular Disease dataset into the expected format"""
    print("="*60)
    print("Organizing Uvular Disease Dataset")
    print("="*60)
    
    # Source directories
    source_train_no = Path("Uvular Disease/train/no")
    source_train_yes = Path("Uvular Disease/train/yes")
    source_test = Path("Uvular Disease/test")
    
    # Destination directories
    dest_base = Path("data/processed")
    
    # Remove existing processed data
    if dest_base.exists():
        print("Removing existing processed data...")
        shutil.rmtree(dest_base)
    
    # Create directory structure
    splits = ['train', 'val', 'test']
    classes = ['normal', 'pharyngitis']
    
    for split in splits:
        for cls in classes:
            (dest_base / split / cls).mkdir(parents=True, exist_ok=True)
    
    print("\nCopying and organizing images...")
    
    # Process 'no' (normal/healthy) images
    print("\nProcessing 'no' class (Normal)...")
    no_images = list(source_train_no.glob('*'))
    no_images = [img for img in no_images if img.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']]
    print(f"Found {len(no_images)} normal images")
    
    # Shuffle and split
    random.shuffle(no_images)
    train_split = int(0.7 * len(no_images))
    val_split = int(0.85 * len(no_images))
    
    no_train = no_images[:train_split]
    no_val = no_images[train_split:val_split]
    no_test = no_images[val_split:]
    
    # Copy to train
    for idx, img in enumerate(tqdm(no_train, desc="Copying normal train")):
        dest = dest_base / 'train' / 'normal' / f'normal_{idx}{img.suffix}'
        shutil.copy(img, dest)
    
    # Copy to val
    for idx, img in enumerate(tqdm(no_val, desc="Copying normal val")):
        dest = dest_base / 'val' / 'normal' / f'normal_{idx}{img.suffix}'
        shutil.copy(img, dest)
    
    # Copy to test
    for idx, img in enumerate(tqdm(no_test, desc="Copying normal test")):
        dest = dest_base / 'test' / 'normal' / f'normal_{idx}{img.suffix}'
        shutil.copy(img, dest)
    
    # Process 'yes' (uvular disease/pharyngitis) images
    print("\nProcessing 'yes' class (Uvular Disease)...")
    yes_images = list(source_train_yes.glob('*'))
    yes_images = [img for img in yes_images if img.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']]
    print(f"Found {len(yes_images)} uvular disease images")
    
    # Shuffle and split
    random.shuffle(yes_images)
    train_split_yes = int(0.7 * len(yes_images))
    val_split_yes = int(0.85 * len(yes_images))
    
    yes_train = yes_images[:train_split_yes]
    yes_val = yes_images[train_split_yes:val_split_yes]
    yes_test = yes_images[val_split_yes:]
    
    # Copy to train
    for idx, img in enumerate(tqdm(yes_train, desc="Copying pharyngitis train")):
        dest = dest_base / 'train' / 'pharyngitis' / f'pharyngitis_{idx}{img.suffix}'
        shutil.copy(img, dest)
    
    # Copy to val
    for idx, img in enumerate(tqdm(yes_val, desc="Copying pharyngitis val")):
        dest = dest_base / 'val' / 'pharyngitis' / f'pharyngitis_{idx}{img.suffix}'
        shutil.copy(img, dest)
    
    # Copy to test
    for idx, img in enumerate(tqdm(yes_test, desc="Copying pharyngitis test")):
        dest = dest_base / 'test' / 'pharyngitis' / f'pharyngitis_{idx}{img.suffix}'
        shutil.copy(img, dest)
    
    # Print summary
    print("\n" + "="*60)
    print("Dataset Organization Complete!")
    print("="*60)
    print(f"\nTrain:")
    print(f"  Normal: {len(no_train)}")
    print(f"  Pharyngitis: {len(yes_train)}")
    print(f"  Total: {len(no_train) + len(yes_train)}")
    
    print(f"\nValidation:")
    print(f"  Normal: {len(no_val)}")
    print(f"  Pharyngitis: {len(yes_val)}")
    print(f"  Total: {len(no_val) + len(yes_val)}")
    
    print(f"\nTest:")
    print(f"  Normal: {len(no_test)}")
    print(f"  Pharyngitis: {len(yes_test)}")
    print(f"  Total: {len(no_test) + len(yes_test)}")
    print("="*60)
    
    return True

def main():
    """Main function to organize and train"""
    print("\n🚀 Starting Uvular Disease Model Training Pipeline\n")
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Step 1: Organize dataset
    organize_uvular_dataset()
    
    # Step 2: Train the model
    print("\n" + "="*60)
    print("Starting Model Training")
    print("="*60)
    
    from train import Trainer
    
    trainer = Trainer()
    trainer.train_model(architecture='resnet50')
    
    print("\n✅ Training Complete!")
    print("="*60)

if __name__ == '__main__':
    main()
