"""
Download pharyngitis dataset from Kaggle
"""
import os
from pathlib import Path
import zipfile
import shutil

def download_from_kaggle():
    """Download dataset using Kaggle API"""
    
    print("=" * 60)
    print("Downloading Pharyngitis Dataset from Kaggle")
    print("=" * 60)
    
    # Check if kaggle is installed
    try:
        import kaggle
    except ImportError:
        print("\n❌ Kaggle package not installed")
        print("Installing kaggle...")
        os.system('pip install kaggle')
        import kaggle
    
    # Check if kaggle credentials exist
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_json = kaggle_dir / 'kaggle.json'
    
    if not kaggle_json.exists():
        print("\n❌ Kaggle API credentials not found!")
        print("\nTo set up Kaggle API:")
        print("1. Go to https://www.kaggle.com/account")
        print("2. Scroll to 'API' section")
        print("3. Click 'Create New API Token'")
        print(f"4. Place the downloaded kaggle.json in: {kaggle_dir}")
        print("\nOR manually download:")
        print("1. Visit: https://www.kaggle.com/datasets/bebeaa/pharyngitis-images-dataset")
        print("2. Click 'Download' button")
        print("3. Extract to 'data/raw' folder")
        return False
    
    # Create data directory
    data_dir = Path('data/raw')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n✓ Kaggle credentials found")
    print(f"Downloading to: {data_dir.absolute()}")
    
    try:
        # Download dataset
        dataset_name = 'bebeaa/pharyngitis-images-dataset'
        print(f"\nDownloading {dataset_name}...")
        
        os.system(f'kaggle datasets download -d {dataset_name} -p "{data_dir}" --unzip')
        
        print("\n✓ Dataset downloaded successfully!")
        
        # Check what was downloaded
        files = list(data_dir.glob('**/*'))
        image_files = [f for f in files if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
        
        print(f"\nFound {len(image_files)} images in dataset")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error downloading dataset: {e}")
        print("\nPlease download manually:")
        print("1. Visit: https://www.kaggle.com/datasets/bebeaa/pharyngitis-images-dataset")
        print("2. Click 'Download' button")
        print("3. Extract to 'data/raw' folder")
        return False

def check_dataset():
    """Check if dataset exists"""
    data_dir = Path('data/raw')
    
    if not data_dir.exists():
        return False, 0
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_count = 0
    
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if Path(file).suffix.lower() in image_extensions:
                image_count += 1
    
    return image_count > 0, image_count

if __name__ == '__main__':
    # Check if dataset already exists
    exists, count = check_dataset()
    
    if exists:
        print(f"\n✓ Dataset already exists with {count} images")
        print(f"Location: {Path('data/raw').absolute()}")
        
        response = input("\nDownload again? (y/n): ")
        if response.lower() != 'y':
            print("Using existing dataset")
            exit(0)
    
    # Download dataset
    success = download_from_kaggle()
    
    if success:
        exists, count = check_dataset()
        if exists and count > 0:
            print(f"\n✓ Ready to train with {count} images")
            print("\nNext step: python quick_train.py")
        else:
            print("\n⚠️  Dataset downloaded but no images found")
            print("Please check the data/raw folder")
