"""
Quick training to teach model: Normal vs Uvular Disease
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import random

from models import create_model

class SimpleDataset(Dataset):
    def __init__(self, image_paths, labels, transform):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        try:
            img = Image.open(self.image_paths[idx]).convert('RGB')
            img = self.transform(img)
            return img, torch.tensor(self.labels[idx], dtype=torch.long)
        except:
            return torch.zeros(3, 224, 224), torch.tensor(self.labels[idx], dtype=torch.long)

print("\n" + "="*60)
print("Quick Training: Normal vs Uvular Disease")
print("="*60)

# Load images
print("\nLoading images...")
normal_dir = Path("Uvular Disease/train/no")
disease_dir = Path("Uvular Disease/train/yes")

normal_imgs = [img for img in normal_dir.glob('*') if img.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']]
disease_imgs = [img for img in disease_dir.glob('*') if img.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']]

print(f"Normal images: {len(normal_imgs)}")
print(f"Uvular disease images: {len(disease_imgs)}")

# Use subset for quick training
random.seed(42)
normal_sample = random.sample(normal_imgs, min(800, len(normal_imgs)))
disease_sample = random.sample(disease_imgs, min(800, len(disease_imgs)))

# Split train/val
normal_train = normal_sample[:600]
normal_val = normal_sample[600:]
disease_train = disease_sample[:600]
disease_val = disease_sample[600:]

# Combine
train_imgs = normal_train + disease_train
train_labels = [0]*len(normal_train) + [1]*len(disease_train)
val_imgs = normal_val + disease_val
val_labels = [0]*len(normal_val) + [1]*len(disease_val)

# Shuffle
combined = list(zip(train_imgs, train_labels))
random.shuffle(combined)
train_imgs, train_labels = zip(*combined)

print(f"\nTraining: {len(train_imgs)} images (Normal: {train_labels.count(0)}, Disease: {train_labels.count(1)})")
print(f"Validation: {len(val_imgs)} images (Normal: {val_labels.count(0)}, Disease: {val_labels.count(1)})")

# Transforms
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Datasets
train_dataset = SimpleDataset(list(train_imgs), list(train_labels), train_transform)
val_dataset = SimpleDataset(val_imgs, val_labels, val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# Model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nDevice: {device}")
print("Loading model...")

model = create_model('resnet50', num_classes=2, pretrained=True, dropout=0.3).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\nStarting training (10 epochs)...\n")

best_acc = 0
for epoch in range(10):
    # Train
    model.train()
    train_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/10")
    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, pred = outputs.max(1)
        total += labels.size(0)
        correct += pred.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.3f}', 'acc': f'{100.*correct/total:.1f}%'})
    
    # Validate
    model.eval()
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, pred = outputs.max(1)
            val_total += labels.size(0)
            val_correct += pred.eq(labels).sum().item()
    
    val_acc = 100. * val_correct / val_total
    print(f"Epoch {epoch+1}: Train Acc: {100.*correct/total:.2f}% | Val Acc: {val_acc:.2f}%")
    
    # Save best
    if val_acc > best_acc:
        best_acc = val_acc
        print(f"✓ Saving best model (Val Acc: {val_acc:.2f}%)")
        torch.save({
            'model_state_dict': model.state_dict(),
            'val_acc': val_acc,
        }, 'models/best_resnet50.pth')

print("\n" + "="*60)
print(f"Training Complete! Best Val Accuracy: {best_acc:.2f}%")
print("="*60)
print("\n✅ Model saved to models/best_resnet50.pth")
print("✅ Ready to use in your web app!")
print("\nThe model now knows:")
print("  - Class 0 = Normal (healthy)")
print("  - Class 1 = Uvular Disease")
