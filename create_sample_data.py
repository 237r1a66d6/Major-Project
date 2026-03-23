"""
Create sample dataset for testing (if real dataset not available)
"""
from PIL import Image, ImageDraw
import numpy as np
from pathlib import Path
import random

def create_sample_pharyngitis_image(size=(224, 224)):
    """Create a synthetic pharyngitis-like image"""
    # Create image with reddish/inflamed appearance
    img = Image.new('RGB', size, color=(220, 180, 180))
    draw = ImageDraw.Draw(img)
    
    # Add some red/inflamed areas
    for _ in range(random.randint(5, 10)):
        x = random.randint(0, size[0])
        y = random.randint(0, size[1])
        r = random.randint(20, 50)
        color = (random.randint(200, 255), random.randint(50, 100), random.randint(50, 100))
        draw.ellipse([x-r, y-r, x+r, y+r], fill=color)
    
    # Add some texture
    pixels = np.array(img)
    noise = np.random.randint(-20, 20, pixels.shape, dtype=np.int16)
    pixels = np.clip(pixels.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(pixels)

def create_sample_normal_image(size=(224, 224)):
    """Create a synthetic normal pharyngeal image"""
    # Create image with healthy pinkish appearance
    img = Image.new('RGB', size, color=(255, 220, 220))
    draw = ImageDraw.Draw(img)
    
    # Add subtle variations
    for _ in range(random.randint(3, 6)):
        x = random.randint(0, size[0])
        y = random.randint(0, size[1])
        r = random.randint(30, 60)
        color = (random.randint(240, 255), random.randint(200, 230), random.randint(200, 230))
        draw.ellipse([x-r, y-r, x+r, y+r], fill=color)
    
    # Add some texture
    pixels = np.array(img)
    noise = np.random.randint(-15, 15, pixels.shape, dtype=np.int16)
    pixels = np.clip(pixels.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(pixels)

def create_sample_dataset(n_samples=50):
    """Create a sample dataset for testing"""
    
    print("Creating sample dataset for testing...")
    print(f"Generating {n_samples} images per class...")
    
    # Create directories
    base_dir = Path('data/raw')
    normal_dir = base_dir / 'normal'
    pharyngitis_dir = base_dir / 'pharyngitis'
    
    normal_dir.mkdir(parents=True, exist_ok=True)
    pharyngitis_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate normal images
    print(f"\nGenerating normal images...")
    for i in range(n_samples):
        img = create_sample_normal_image()
        img.save(normal_dir / f'normal_{i:03d}.png')
        if (i + 1) % 10 == 0:
            print(f"  Generated {i+1}/{n_samples} normal images")
    
    # Generate pharyngitis images
    print(f"\nGenerating pharyngitis images...")
    for i in range(n_samples):
        img = create_sample_pharyngitis_image()
        img.save(pharyngitis_dir / f'pharyngitis_{i:03d}.png')
        if (i + 1) % 10 == 0:
            print(f"  Generated {i+1}/{n_samples} pharyngitis images")
    
    print(f"\n✓ Sample dataset created!")
    print(f"Location: {base_dir.absolute()}")
    print(f"Total images: {n_samples * 2}")
    print("\nNote: This is synthetic data for testing purposes.")
    print("For real accuracy, download the actual pharyngitis dataset.")

if __name__ == '__main__':
    import sys
    
    n_samples = 50
    if len(sys.argv) > 1:
        n_samples = int(sys.argv[1])
    
    create_sample_dataset(n_samples)
    
    print("\nNext step: python quick_train.py")
