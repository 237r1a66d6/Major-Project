import os
import yaml
import json
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from pathlib import Path
from typing import Dict, List, Tuple
from sklearn.model_selection import train_test_split
import shutil
from tqdm import tqdm

class DatasetManager:
    """Manages dataset loading, preprocessing, and splitting"""
    
    def __init__(self, config_path: str = 'config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_dir = Path(self.config['dataset']['data_dir'])
        self.processed_dir = Path(self.config['dataset']['processed_dir'])
        self.image_size = tuple(self.config['image']['size'])
        
    def download_dataset(self):
        """Download dataset from Kaggle"""
        print("Downloading dataset from Kaggle...")
        kaggle_dataset = self.config['dataset']['kaggle_dataset']
        
        # Create data directory
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Download using Kaggle API
        os.system(f'kaggle datasets download -d {kaggle_dataset} -p {self.data_dir} --unzip')
        print(f"Dataset downloaded to {self.data_dir}")
    
    def load_and_organize_data(self) -> pd.DataFrame:
        """Load images and create metadata dataframe"""
        print("Loading and organizing dataset...")
        
        data_records = []
        
        # Scan directory for images
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    file_path = os.path.join(root, file)
                    
                    # Determine label from directory structure or filename
                    label = self._determine_label(file_path)
                    
                    data_records.append({
                        'image_path': file_path,
                        'filename': file,
                        'label': label,
                        'label_name': 'pharyngitis' if label == 1 else 'normal'
                    })
        
        df = pd.DataFrame(data_records)
        print(f"Found {len(df)} images")
        print(f"Label distribution:\n{df['label_name'].value_counts()}")
        
        return df
    
    def _determine_label(self, file_path: str) -> int:
        """Determine label based on file path or name"""
        file_path_lower = file_path.lower()
        
        # Check if path contains pharyngitis indicators
        if any(keyword in file_path_lower for keyword in ['pharyngitis', 'infected', 'positive', 'disease']):
            return 1
        elif any(keyword in file_path_lower for keyword in ['normal', 'healthy', 'negative']):
            return 0
        else:
            # Default classification based on directory structure
            return 1 if 'pharyngitis' in file_path_lower else 0
    
    def preprocess_image(self, image_path: str, save_path: str = None) -> np.ndarray:
        """Preprocess a single image"""
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize
        image = cv2.resize(image, self.image_size)
        
        # Apply preprocessing
        image = self._apply_preprocessing(image)
        
        # Save if path provided
        if save_path:
            Image.fromarray(image).save(save_path)
        
        return image
    
    def _apply_preprocessing(self, image: np.ndarray) -> np.ndarray:
        """Apply preprocessing techniques"""
        # Enhance contrast
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        return image
    
    def split_dataset(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split dataset into train, validation, and test sets"""
        train_split = self.config['dataset']['train_split']
        val_split = self.config['dataset']['val_split']
        
        # First split: train and temp (val + test)
        train_df, temp_df = train_test_split(
            df, 
            train_size=train_split, 
            stratify=df['label'],
            random_state=42
        )
        
        # Second split: validation and test
        val_size = val_split / (val_split + self.config['dataset']['test_split'])
        val_df, test_df = train_test_split(
            temp_df,
            train_size=val_size,
            stratify=temp_df['label'],
            random_state=42
        )
        
        print(f"Dataset split:")
        print(f"  Train: {len(train_df)} samples")
        print(f"  Validation: {len(val_df)} samples")
        print(f"  Test: {len(test_df)} samples")
        
        return train_df, val_df, test_df
    
    def prepare_processed_dataset(self, df: pd.DataFrame, split_name: str):
        """Preprocess and save images to processed directory"""
        split_dir = self.processed_dir / split_name
        
        for label_name in ['normal', 'pharyngitis']:
            (split_dir / label_name).mkdir(parents=True, exist_ok=True)
        
        print(f"Processing {split_name} images...")
        for idx, row in tqdm(df.iterrows(), total=len(df)):
            label_dir = split_dir / row['label_name']
            save_path = label_dir / f"{idx}_{row['filename']}"
            
            try:
                self.preprocess_image(row['image_path'], str(save_path))
            except Exception as e:
                print(f"Error processing {row['image_path']}: {e}")
    
    def run_full_pipeline(self):
        """Run complete data preparation pipeline"""
        print("=" * 50)
        print("Starting Data Preparation Pipeline")
        print("=" * 50)
        
        # Step 1: Download dataset (if needed)
        if not self.data_dir.exists() or len(list(self.data_dir.glob('*'))) == 0:
            try:
                self.download_dataset()
            except Exception as e:
                print(f"Could not download dataset: {e}")
                print("Please download manually from Kaggle and place in 'data/raw' folder")
                return
        
        # Step 2: Load and organize
        df = self.load_and_organize_data()
        
        # Step 3: Split dataset
        train_df, val_df, test_df = self.split_dataset(df)
        
        # Step 4: Process and save
        self.prepare_processed_dataset(train_df, 'train')
        self.prepare_processed_dataset(val_df, 'val')
        self.prepare_processed_dataset(test_df, 'test')
        
        # Step 5: Save metadata
        metadata = {
            'train': train_df.to_dict('records'),
            'val': val_df.to_dict('records'),
            'test': test_df.to_dict('records')
        }
        
        with open(self.processed_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print("=" * 50)
        print("Data preparation complete!")
        print(f"Processed data saved to: {self.processed_dir}")
        print("=" * 50)

if __name__ == '__main__':
    manager = DatasetManager()
    manager.run_full_pipeline()
