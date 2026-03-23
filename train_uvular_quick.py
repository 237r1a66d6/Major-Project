"""
Quick training on Uvular Disease Dataset
Uses the dataset directly without copying files
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import yaml
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from datetime import datetime

from models import create_model

class UvularDataset(Dataset):
    """Custom Dataset for Uvular Disease Images"""
    
    def __init__(self, image_paths, labels, is_training=False):
        self.image_paths = image_paths
        self.labels = labels
        self.is_training = is_training
        
        # Albumentations transforms
        if is_training:
            self.augmentation = A.Compose([
                A.Resize(224, 224),
                A.RandomRotate90(p=0.5),
                A.Flip(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.5),
                A.OneOf([
                    A.GaussNoise(var_limit=(10.0, 50.0)),
                    A.GaussianBlur(),
                    A.MotionBlur(),
                ], p=0.3),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            self.augmentation = A.Compose([
                A.Resize(224, 224),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            image = np.array(image)
            
            # Apply augmentation
            if self.augmentation:
                augmented = self.augmentation(image=image)
                image = augmented['image']
            
            return image, torch.tensor(label, dtype=torch.long)
        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            # Return a black image as fallback
            image = torch.zeros(3, 224, 224)
            return image, torch.tensor(label, dtype=torch.long)

def load_uvular_dataset(batch_size=32):
    """Load Uvular Disease dataset"""
    print("Loading Uvular Disease Dataset...")
    
    train_no_dir = Path("Uvular Disease/train/no")
    train_yes_dir = Path("Uvular Disease/train/yes")
    
    # Collect all image paths
    print("Scanning training directories...")
    train_no_images = list(train_no_dir.glob('*'))
    train_yes_images = list(train_yes_dir.glob('*'))
    
    # Filter valid image files
    train_no_images = [img for img in train_no_images if img.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp', '.gif']]
    train_yes_images = [img for img in train_yes_images if img.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp', '.gif']]
    
    print(f"Found {len(train_no_images)} normal images")
    print(f"Found {len(train_yes_images)} uvular disease images")
    
    # Create train/val split (85% train, 15% val)
    import random
    random.seed(42)
    random.shuffle(train_no_images)
    random.shuffle(train_yes_images)
    
    no_split = int(0.85 * len(train_no_images))
    yes_split = int(0.85 * len(train_yes_images))
    
    # Training data
    train_images = train_no_images[:no_split] + train_yes_images[:yes_split]
    train_labels = [0] * no_split + [1] * yes_split
    
    # Validation data
    val_images = train_no_images[no_split:] + train_yes_images[yes_split:]
    val_labels = [0] * (len(train_no_images) - no_split) + [1] * (len(train_yes_images) - yes_split)
    
    # Shuffle training data
    combined = list(zip(train_images, train_labels))
    random.shuffle(combined)
    train_images, train_labels = zip(*combined)
    
    print(f"\nDataset split:")
    print(f"  Training: {len(train_images)} images (Normal: {train_labels.count(0)}, Disease: {train_labels.count(1)})")
    print(f"  Validation: {len(val_images)} images (Normal: {val_labels.count(0)}, Disease: {val_labels.count(1)})")
    
    # Create datasets
    train_dataset = UvularDataset(list(train_images), list(train_labels), is_training=True)
    val_dataset = UvularDataset(val_images, val_labels, is_training=False)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    
    return train_loader, val_loader

def train_model():
    """Train the model"""
    print("\n" + "="*60)
    print("Training ResNet50 on Uvular Disease Dataset")
    print("="*60 + "\n")
    
    # Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Load data
    train_loader, val_loader = load_uvular_dataset(batch_size=32)
    
    # Create model
    model = create_model(
        architecture='resnet50',
        num_classes=2,
        pretrained=True,
        dropout=0.3
    ).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    
    # Training parameters
    epochs = 20
    best_val_acc = 0.0
    patience_counter = 0
    early_stopping_patience = 5
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    print("Starting training...\n")
    
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        print("-" * 40)
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        train_pbar = tqdm(train_loader, desc="Training")
        for images, labels in train_pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            train_pbar.set_postfix({'loss': loss.item(), 'acc': 100.*train_correct/train_total})
        
        train_loss /= len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc="Validation")
            for images, labels in val_pbar:
                images, labels = images.to(device), labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
                val_pbar.set_postfix({'loss': loss.item(), 'acc': 100.*val_correct/val_total})
        
        val_loss /= len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        # Update history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            print(f"  ✓ New best model! Saving to models/best_resnet50.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, 'models/best_resnet50.pth')
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{early_stopping_patience})")
        
        print()
        
        # Early stopping
        if patience_counter >= early_stopping_patience:
            print(f"Early stopping triggered after {epoch+1} epochs")
            break
    
    print("="*60)
    print(f"Training Complete!")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print("="*60)
    
    # Save training history
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    
    results = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'best_val_acc': best_val_acc,
        'history': history,
        'model': 'resnet50',
        'dataset': 'Uvular Disease'
    }
    
    with open(results_dir / 'training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n✅ Model saved and ready to use!")

if __name__ == '__main__':
    train_model()
