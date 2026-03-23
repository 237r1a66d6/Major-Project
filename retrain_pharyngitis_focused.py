"""
Focused Pharyngitis Detection Training
Specifically trained to distinguish pharyngitis symptoms from normal throat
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
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from models import create_model

class FocalLoss(nn.Module):
    """Focal Loss to handle class imbalance and focus on hard examples"""
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

class PharyngitisDataset(Dataset):
    """Dataset with strong augmentation for pharyngitis detection"""
    
    def __init__(self, image_paths, labels, is_training=True):
        self.image_paths = image_paths
        self.labels = labels
        self.is_training = is_training
        
        if is_training:
            # Strong augmentation to learn pharyngitis features
            self.transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomCrop((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomRotation(30),
                transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
                # Color augmentation - critical for throat inflammation detection
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.15),
                transforms.RandomApply([
                    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))
                ], p=0.3),
                transforms.RandomApply([
                    transforms.RandomAdjustSharpness(sharpness_factor=2)
                ], p=0.3),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                # Random erasing to prevent overfitting
                transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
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
            image = Image.open(str(self.image_paths[idx])).convert('RGB')
            image = self.transform(image)
            label = self.labels[idx]
            return image, label
        except Exception as e:
            print(f"Error loading {self.image_paths[idx]}: {e}")
            return torch.zeros(3, 224, 224), self.labels[idx]

def load_dataset():
    """Load pharyngitis dataset"""
    processed_dir = Path('data/processed')
    
    all_paths = []
    all_labels = []
    
    # Load from all splits for better training
    for split in ['train', 'val']:
        split_dir = processed_dir / split
        
        # Normal images
        normal_dir = split_dir / 'normal'
        if normal_dir.exists():
            for img_path in normal_dir.glob('*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    all_paths.append(img_path)
                    all_labels.append(0)
        
        # Pharyngitis images
        phar_dir = split_dir / 'pharyngitis'
        if phar_dir.exists():
            for img_path in phar_dir.glob('*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    all_paths.append(img_path)
                    all_labels.append(1)
    
    return all_paths, all_labels

def train_pharyngitis_model(epochs=30, batch_size=16):
    """Train model specifically for pharyngitis detection"""
    
    print("=" * 80)
    print("PHARYNGITIS DETECTION TRAINING - FOCUSED ON ACCURATE CLASSIFICATION")
    print("=" * 80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Load data
    print("\nLoading dataset...")
    image_paths, labels = load_dataset()
    
    if len(image_paths) == 0:
        print("❌ No images found!")
        return False
    
    normal_count = labels.count(0)
    phar_count = labels.count(1)
    
    print(f"Total images: {len(image_paths)}")
    print(f"  Normal: {normal_count}")
    print(f"  Pharyngitis: {phar_count}")
    print(f"  Class ratio: {phar_count/normal_count:.2f}")
    
    # Split with stratification
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.20, random_state=42, stratify=labels
    )
    
    print(f"\nSplit:")
    print(f"  Training: {len(train_paths)} images")
    print(f"    - Normal: {train_labels.count(0)}")
    print(f"    - Pharyngitis: {train_labels.count(1)}")
    print(f"  Validation: {len(val_paths)} images")
    print(f"    - Normal: {val_labels.count(0)}")
    print(f"    - Pharyngitis: {val_labels.count(1)}")
    
    # Create datasets
    train_dataset = PharyngitisDataset(train_paths, train_labels, is_training=True)
    val_dataset = PharyngitisDataset(val_paths, val_labels, is_training=False)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                              num_workers=0, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Create model
    print("\nCreating ResNet50 model...")
    model = create_model('resnet50', num_classes=2, pretrained=True, dropout=0.5)
    model = model.to(device)
    
    # Use Focal Loss for better handling of misclassifications
    criterion = FocalLoss(alpha=0.75, gamma=2.0)  # Higher alpha to penalize pharyngitis misclassification more
    
    # Optimizer with weight decay
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.02)
    
    # Aggressive learning rate scheduling
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, T_mult=2, eta_min=1e-6
    )
    
    # Training
    print("\n" + "=" * 80)
    print("TRAINING STARTED")
    print("=" * 80)
    
    best_val_acc = 0.0
    best_pharyngitis_recall = 0.0
    best_model_state = None
    no_improve_count = 0
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'pharyngitis_recall': []
    }
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_preds = []
        train_true = []
        
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [TRAIN]")
        for images, labels in train_bar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_true.extend(labels.cpu().numpy())
            
            train_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss /= len(train_loader)
        train_acc = accuracy_score(train_true, train_preds)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_true = []
        
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [VAL]  ")
            for images, labels in val_bar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_true.extend(labels.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_acc = accuracy_score(val_true, val_preds)
        
        # Calculate pharyngitis recall (most important metric)
        cm = confusion_matrix(val_true, val_preds)
        if len(cm) == 2 and cm[1][1] + cm[1][0] > 0:
            pharyngitis_recall = cm[1][1] / (cm[1][1] + cm[1][0])
        else:
            pharyngitis_recall = 0.0
        
        # Update scheduler
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['pharyngitis_recall'].append(pharyngitis_recall)
        
        # Print results
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{epochs} Results:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
        print(f"  Pharyngitis Recall: {pharyngitis_recall:.4f} (Critical metric!)")
        print(f"  Learning Rate: {current_lr:.6f}")
        
        # Confusion matrix
        print(f"\n  Confusion Matrix:")
        print(f"                Predicted")
        print(f"              Normal  Pharyngitis")
        if len(cm) == 2:
            print(f"  Normal        {cm[0][0]:4d}      {cm[0][1]:4d}")
            print(f"  Pharyngitis   {cm[1][0]:4d}      {cm[1][1]:4d}")
        
        # Save best model based on pharyngitis recall (prioritize not missing pharyngitis)
        if pharyngitis_recall > best_pharyngitis_recall or (pharyngitis_recall == best_pharyngitis_recall and val_acc > best_val_acc):
            best_val_acc = val_acc
            best_pharyngitis_recall = pharyngitis_recall
            best_model_state = model.state_dict().copy()
            torch.save(best_model_state, 'models/best_resnet50.pth')
            print(f"  ✅ NEW BEST MODEL! Pharyngitis Recall: {pharyngitis_recall:.4f}, Val Acc: {val_acc:.4f}")
            no_improve_count = 0
        else:
            no_improve_count += 1
            print(f"  No improvement ({no_improve_count} epochs)")
        
        print(f"{'='*80}")
        
        # Early stopping
        if no_improve_count >= 8:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break
    
    # Load best model
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    model.load_state_dict(best_model_state)
    
    # Final evaluation
    print("\nFinal Evaluation:")
    model.eval()
    all_preds = []
    all_true = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(labels.numpy())
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(all_true, all_preds, 
                                target_names=['Normal', 'Pharyngitis'],
                                digits=4))
    
    # Confusion matrix
    cm = confusion_matrix(all_true, all_preds)
    print("\nFinal Confusion Matrix:")
    print("                Predicted")
    print("              Normal  Pharyngitis")
    print(f"Normal        {cm[0][0]:6d}  {cm[0][1]:11d}")
    print(f"Pharyngitis   {cm[1][0]:6d}  {cm[1][1]:11d}")
    
    # Save results
    results = {
        'best_val_acc': float(best_val_acc),
        'best_pharyngitis_recall': float(best_pharyngitis_recall),
        'final_confusion_matrix': cm.tolist(),
        'epochs_trained': epoch + 1,
        'total_images': len(image_paths),
        'train_images': len(train_paths),
        'val_images': len(val_paths)
    }
    
    with open('results/training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "=" * 80)
    print("✅ MODEL SAVED AND READY!")
    print("=" * 80)
    print(f"Best Validation Accuracy: {best_val_acc:.4f}")
    print(f"Best Pharyngitis Recall: {best_pharyngitis_recall:.4f}")
    print("\n⚠️  IMPORTANT: Pharyngitis recall is the critical metric!")
    print("   This shows how well the model detects actual pharyngitis cases.")
    print("\nModel saved to: models/best_resnet50.pth")
    print("\nRestart the server to use the new model:")
    print("  python app.py")
    
    return True

if __name__ == "__main__":
    train_pharyngitis_model(epochs=30, batch_size=16)
