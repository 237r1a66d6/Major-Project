"""
Quick retraining script for the pharyngitis detection model
Uses existing raw data to retrain with proper settings
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import yaml
from pathlib import Path
from tqdm import tqdm
import json

from models import create_model

class SimpleImageDataset(Dataset):
    """Simple dataset loader for pharyngitis images"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def load_data():
    """Load data from raw directory"""
    print("Loading data from raw directory...")
    
    data_dir = Path("data/raw")
    image_paths = []
    labels = []
    
    # Supported image extensions
    extensions = ['*.png', '*.jpg', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']
    
    # Load normal images (label 0)
    normal_dir = data_dir / "normal"
    for ext in extensions:
        for img_path in normal_dir.glob(ext):
            image_paths.append(str(img_path))
            labels.append(0)
    
    # Load pharyngitis images (label 1)
    pharyngitis_dir = data_dir / "pharyngitis"
    for ext in extensions:
        for img_path in pharyngitis_dir.glob(ext):
            image_paths.append(str(img_path))
            labels.append(1)
    
    print(f"Total images: {len(image_paths)}")
    print(f"Normal: {labels.count(0)}, Pharyngitis: {labels.count(1)}")
    
    return image_paths, labels

def get_transforms():
    """Get data transforms"""
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def train_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc="Training")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': total_loss/len(loader), 'acc': 100*correct/total})
    
    return total_loss / len(loader), correct / total

def validate(model, loader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    return total_loss / len(loader), correct / total

def main():
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Load data
    image_paths, labels = load_data()
    
    # Create datasets
    train_transform, val_transform = get_transforms()
    
    # Split data (70% train, 30% validation)
    dataset_size = len(image_paths)
    train_size = int(0.7 * dataset_size)
    val_size = dataset_size - train_size
    
    # Create full dataset first
    full_dataset = SimpleImageDataset(image_paths, labels, transform=train_transform)
    
    # Split
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Update val_dataset transform
    val_dataset.dataset.transform = val_transform
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    print(f"\nDataset split:")
    print(f"Training: {len(train_dataset)} images")
    print(f"Validation: {len(val_dataset)} images")
    
    # Create model
    print("\nCreating model...")
    model = create_model(
        architecture='resnet50',
        num_classes=2,
        pretrained=True,  # Use pretrained weights
        dropout=0.3
    )
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    
    # Training
    print("\nStarting training...")
    best_val_acc = 0.0
    num_epochs = 30
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print(f"New best model! Saving...")
            
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'val_acc': val_acc,
                'train_acc': train_acc
            }
            
            model_path = Path("models/best_resnet50.pth")
            torch.save(checkpoint, model_path)
            print(f"Model saved to {model_path}")
    
    print(f"\nTraining complete! Best validation accuracy: {best_val_acc:.4f}")
    
    # Save results
    results = {
        'best_val_acc': float(best_val_acc),
        'total_images': len(image_paths),
        'train_images': len(train_dataset),
        'val_images': len(val_dataset)
    }
    
    with open('results/training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\nResults saved to results/training_results.json")

if __name__ == '__main__':
    main()
