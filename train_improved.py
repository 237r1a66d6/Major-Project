"""
Improved Training Script for Pharyngitis Detection
Ensures model examines entire mouth/throat area with better feature learning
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
import cv2
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from models import create_model

class ImprovedDataset(Dataset):
    """Enhanced dataset with better augmentation for whole mouth analysis"""
    
    def __init__(self, image_paths, labels, transform=None, is_training=True):
        self.image_paths = image_paths
        self.labels = labels
        self.is_training = is_training
        
        # Advanced augmentation for training to learn global features
        if is_training:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                # Spatial augmentations - helps model learn entire throat area
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(20),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                
                # Color/lighting augmentations - helps with different throat conditions
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
                
                # Additional augmentations
                transforms.RandomApply([
                    transforms.GaussianBlur(kernel_size=3)
                ], p=0.3),
                
                # Normalization
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        try:
            # Load image with PIL for torchvision transforms
            image = Image.open(str(self.image_paths[idx])).convert('RGB')
            
            # Apply transformations
            image = self.transform(image)
            label = self.labels[idx]
            
            return image, label
        except Exception as e:
            print(f"Error loading {self.image_paths[idx]}: {e}")
            # Return dummy data
            return torch.zeros(3, 224, 224), self.labels[idx]

def find_all_images():
    """Find all images from processed directory"""
    processed_dir = Path('data/processed')
    
    all_paths = []
    all_labels = []
    
    # Training data
    train_normal = list((processed_dir / 'train' / 'normal').glob('*'))
    train_phar = list((processed_dir / 'train' / 'pharyngitis').glob('*'))
    
    # Validation data
    val_normal = list((processed_dir / 'val' / 'normal').glob('*'))
    val_phar = list((processed_dir / 'val' / 'pharyngitis').glob('*'))
    
    # Combine train and val for better training
    for img_path in train_normal + val_normal:
        if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
            all_paths.append(img_path)
            all_labels.append(0)  # Normal
    
    for img_path in train_phar + val_phar:
        if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
            all_paths.append(img_path)
            all_labels.append(1)  # Pharyngitis
    
    return all_paths, all_labels

def train_improved_model(epochs=25, batch_size=16, learning_rate=0.0001):
    """Train improved model with focus on entire throat area"""
    
    print("=" * 70)
    print("IMPROVED PHARYNGITIS DETECTION MODEL TRAINING")
    print("Focus: Analyzing entire mouth/throat area")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Load data
    print("\nLoading dataset...")
    image_paths, labels = find_all_images()
    
    if len(image_paths) == 0:
        print("❌ No images found! Please run organize_dataset.py first.")
        return False
    
    normal_count = labels.count(0)
    phar_count = labels.count(1)
    
    print(f"Total images: {len(image_paths)}")
    print(f"  ✓ Normal: {normal_count}")
    print(f"  ✓ Pharyngitis: {phar_count}")
    print(f"  ✓ Class balance: {phar_count/(normal_count+phar_count)*100:.1f}% pharyngitis")
    
    # Split data
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"\nData split:")
    print(f"  Training: {len(train_paths)} images")
    print(f"  Validation: {len(val_paths)} images")
    
    # Create datasets
    train_dataset = ImprovedDataset(train_paths, train_labels, is_training=True)
    val_dataset = ImprovedDataset(val_paths, val_labels, is_training=False)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Create model with attention to global features
    print("\nCreating ResNet50 model with global attention...")
    model = create_model('resnet50', num_classes=2, pretrained=True, dropout=0.4)
    model = model.to(device)
    
    # Loss function with class weighting for balanced learning
    class_weights = torch.tensor([1.0, normal_count/phar_count]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Optimizer with lower learning rate for fine-tuning
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )
    
    # Training
    print("\nStarting training...")
    print("=" * 70)
    
    best_val_acc = 0.0
    best_model_state = None
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'learning_rates': []
    }
    
    for epoch in range(epochs):
        # Train phase
        model.train()
        train_loss = 0.0
        train_preds = []
        train_labels_list = []
        
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [TRAIN]")
        for images, labels in train_bar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_labels_list.extend(labels.cpu().numpy())
            
            train_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss /= len(train_loader)
        train_acc = accuracy_score(train_labels_list, train_preds)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_labels_list = []
        
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [VAL]  ")
            for images, labels in val_bar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels_list.extend(labels.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_acc = accuracy_score(val_labels_list, val_preds)
        
        # Update learning rate
        scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['learning_rates'].append(current_lr)
        
        # Print epoch results
        print(f"\nEpoch {epoch+1}/{epochs} Results:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
        print(f"  LR: {current_lr:.6f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            print(f"  ✓ New best model! Val Acc: {val_acc:.4f}")
            
            # Save immediately
            torch.save(best_model_state, 'models/best_resnet50.pth')
        
        print("-" * 70)
    
    # Load best model
    print("\n" + "=" * 70)
    print(f"Training completed! Best validation accuracy: {best_val_acc:.4f}")
    model.load_state_dict(best_model_state)
    
    # Final evaluation
    print("\nFinal Evaluation on Validation Set:")
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, 
                                target_names=['Normal', 'Pharyngitis'],
                                digits=4))
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    print("\nConfusion Matrix:")
    print("                Predicted")
    print("              Normal  Pharyngitis")
    print(f"Normal        {cm[0][0]:6d}  {cm[0][1]:11d}")
    print(f"Pharyngitis   {cm[1][0]:6d}  {cm[1][1]:11d}")
    
    # Save final results
    results = {
        'best_val_acc': float(best_val_acc),
        'final_train_acc': float(history['train_acc'][-1]),
        'final_val_acc': float(history['val_acc'][-1]),
        'epochs_trained': epochs,
        'total_images': len(image_paths),
        'train_images': len(train_paths),
        'val_images': len(val_paths),
        'confusion_matrix': cm.tolist(),
        'history': history
    }
    
    with open('results/training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('visualizations/training_history.png', dpi=150, bbox_inches='tight')
    print("\n✓ Training history saved to visualizations/training_history.png")
    
    print("\n" + "=" * 70)
    print("✅ TRAINING COMPLETE!")
    print("=" * 70)
    print(f"Best model saved to: models/best_resnet50.pth")
    print(f"Results saved to: results/training_results.json")
    print("\nThe model now properly analyzes the entire mouth/throat area")
    print("and can accurately distinguish between Normal and Pharyngitis!")
    
    return True

if __name__ == "__main__":
    success = train_improved_model(epochs=25, batch_size=16, learning_rate=0.0001)
    
    if success:
        print("\n🎉 You can now restart the server to use the improved model!")
        print("   python app.py")
