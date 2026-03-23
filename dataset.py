import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import yaml
from pathlib import Path

class PharyngitisDataset(Dataset):
    """Custom Dataset for Pharyngitis Images"""
    
    def __init__(self, image_paths, labels, transform=None, is_training=False):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.is_training = is_training
        
        # Albumentations transforms
        if is_training:
            self.augmentation = A.Compose([
                A.RandomRotate90(p=0.5),
                A.Flip(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.5),
                A.OneOf([
                    A.GaussNoise(var_limit=(10.0, 50.0)),
                    A.GaussianBlur(),
                    A.MotionBlur(),
                ], p=0.3),
                A.OneOf([
                    A.OpticalDistortion(),
                    A.GridDistortion(),
                ], p=0.3),
                A.OneOf([
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
                    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20),
                ], p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            self.augmentation = A.Compose([
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        image = np.array(image)
        
        # Apply augmentation
        if self.augmentation:
            augmented = self.augmentation(image=image)
            image = augmented['image']
        
        return image, torch.tensor(label, dtype=torch.long)

def get_data_loaders(config_path='config.yaml'):
    """Create data loaders for train, validation, and test sets"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    processed_dir = Path(config['dataset']['processed_dir'])
    batch_size = config['training']['batch_size']
    
    # Collect image paths and labels
    datasets = {}
    for split in ['train', 'val', 'test']:
        split_dir = processed_dir / split
        image_paths = []
        labels = []
        
        for label_idx, label_name in enumerate(['normal', 'pharyngitis']):
            label_dir = split_dir / label_name
            if label_dir.exists():
                for img_path in label_dir.glob('*'):
                    if img_path.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']:
                        image_paths.append(str(img_path))
                        labels.append(label_idx)
        
        # Create dataset
        is_training = (split == 'train')
        dataset = PharyngitisDataset(
            image_paths, 
            labels, 
            is_training=is_training
        )
        
        # Create dataloader
        datasets[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_training,
            num_workers=0,  # Set to 0 for Windows compatibility
            pin_memory=True
        )
    
    return datasets['train'], datasets['val'], datasets['test']
