"""
Quick training script to train the model on pharyngitis dataset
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
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from models import create_model

class SimpleDataset(Dataset):
    """Simple dataset for pharyngitis images"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        try:
            image = Image.open(self.image_paths[idx]).convert('RGB')
            image = self.transform(image)
            label = self.labels[idx]
            return image, label
        except Exception as e:
            print(f"Error loading {self.image_paths[idx]}: {e}")
            # Return a dummy image if loading fails
            image = torch.zeros(3, 224, 224)
            return image, self.labels[idx]

def find_images_in_directory(directory):
    """Find all images in directory"""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_paths = []
    labels = []
    
    directory = Path(directory)
    
    # Look for images in subdirectories named 'normal', 'pharyngitis', or similar
    for root, dirs, files in os.walk(directory):
        root_path = Path(root)
        folder_name = root_path.name.lower()
        
        # Determine label from folder name
        if 'normal' in folder_name or 'healthy' in folder_name or 'negative' in folder_name:
            label = 0  # Normal
        elif 'pharyngitis' in folder_name or 'infected' in folder_name or 'positive' in folder_name:
            label = 1  # Pharyngitis
        else:
            # Skip if can't determine label
            continue
        
        for file in files:
            if Path(file).suffix.lower() in image_extensions:
                image_paths.append(str(root_path / file))
                labels.append(label)
    
    return image_paths, labels

def train_model_quick(data_dir='data/raw', epochs=10, batch_size=16):
    """Quick training function"""
    
    print("=" * 60)
    print("Quick Training - Pharyngitis Detection Model")
    print("=" * 60)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Find images
    print("\nSearching for images...")
    image_paths, labels = find_images_in_directory(data_dir)
    
    if len(image_paths) == 0:
        print("\n❌ No images found in the dataset!")
        print(f"Please download the dataset to: {data_dir}")
        print("\nTo download manually:")
        print("1. Go to: https://www.kaggle.com/datasets/bebeaa/pharyngitis-images-dataset")
        print("2. Download and extract to 'data/raw' folder")
        return False
    
    print(f"Found {len(image_paths)} images")
    
    # Count labels
    normal_count = labels.count(0)
    pharyngitis_count = labels.count(1)
    print(f"  Normal: {normal_count}")
    print(f"  Pharyngitis: {pharyngitis_count}")
    
    if normal_count == 0 or pharyngitis_count == 0:
        print("\n⚠️  Warning: Only one class found. Need both normal and pharyngitis images.")
    
    # Split data
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"\nTrain: {len(train_paths)}, Validation: {len(val_paths)}")
    
    # Create datasets with augmentation
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = SimpleDataset(train_paths, train_labels, train_transform)
    val_dataset = SimpleDataset(val_paths, val_labels, val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Create model
    print("\nCreating ResNet50 model...")
    model = create_model('resnet50', num_classes=2, pretrained=True, dropout=0.3)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    
    # Training loop
    print("\nStarting training...")
    print("-" * 60)
    
    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        train_preds = []
        train_labels_list = []
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for images, labels in progress_bar:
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
            
            progress_bar.set_postfix({'loss': loss.item()})
        
        train_loss /= len(train_loader)
        train_acc = accuracy_score(train_labels_list, train_preds)
        
        # Validate
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_labels_list = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels_list.extend(labels.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_acc = accuracy_score(val_labels_list, val_preds)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, "
              f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
            # Save model
            models_dir = Path('models')
            models_dir.mkdir(exist_ok=True)
            model_path = models_dir / 'best_resnet50.pth'
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'architecture': 'resnet50'
            }, model_path)
            
            print(f"  ✓ Saved best model (val_acc: {val_acc:.4f})")
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"Best Validation Accuracy: {best_val_acc:.4f}")
    print("=" * 60)
    
    # Plot confusion matrix
    cm = confusion_matrix(val_labels_list, val_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Pharyngitis'],
                yticklabels=['Normal', 'Pharyngitis'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    viz_dir = Path('visualizations')
    viz_dir.mkdir(exist_ok=True)
    plt.savefig(viz_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
    print(f"\nSaved confusion matrix to: visualizations/confusion_matrix.png")
    plt.close()
    
    # Plot training history
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'], label='Validation')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(history['train_acc'], label='Train')
    axes[1].plot(history['val_acc'], label='Validation')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(viz_dir / 'training_history.png', dpi=300, bbox_inches='tight')
    print(f"Saved training history to: visualizations/training_history.png")
    plt.close()
    
    # Save results
    results = {
        'best_val_acc': float(best_val_acc),
        'final_train_acc': float(history['train_acc'][-1]),
        'final_val_acc': float(history['val_acc'][-1]),
        'epochs_trained': epochs,
        'total_images': len(image_paths),
        'train_images': len(train_paths),
        'val_images': len(val_paths),
        'confusion_matrix': cm.tolist()
    }
    
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / 'training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nModel ready for use!")
    print(f"Restart the Flask server to load the trained model.")
    
    return True

if __name__ == '__main__':
    import sys
    
    # Check if data directory is provided
    data_dir = 'data/raw'
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    
    # Check if dataset exists
    if not Path(data_dir).exists():
        print(f"\n❌ Dataset directory not found: {data_dir}")
        print("\nTo get the dataset:")
        print("1. Download from: https://www.kaggle.com/datasets/bebeaa/pharyngitis-images-dataset")
        print("2. Extract to 'data/raw' folder")
        print("\nOr run: python data_preparation.py")
    else:
        # Train the model
        success = train_model_quick(data_dir=data_dir, epochs=15, batch_size=16)
        
        if success:
            print("\n✓ Training successful!")
            print("\nNext steps:")
            print("1. Restart the Flask server: python app.py")
            print("2. Open http://127.0.0.1:5000 in your browser")
            print("3. Upload images to test the trained model")
