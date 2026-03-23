# Quick Start Guide

## For First-Time Users

### Step 1: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 2: Download Dataset

**Option A: Automatic (Recommended)**
```powershell
python data_preparation.py
```

**Option B: Manual**
1. Download from: https://www.kaggle.com/datasets/bebeaa/pharyngitis-images-dataset
2. Extract to `data/raw/`
3. Run: `python data_preparation.py`

### Step 3: Train Model

Train a single model (fastest):
```powershell
python -c "from train import Trainer; t = Trainer(); t.train_model('resnet50')"
```

Or train all models (best performance):
```powershell
python train.py
```

**Expected Training Time:**
- ResNet50: ~2-3 hours (with GPU) or 8-10 hours (CPU)
- EfficientNet-B3: ~3-4 hours (with GPU) or 10-12 hours (CPU)
- DenseNet121: ~2-3 hours (with GPU) or 8-10 hours (CPU)

### Step 4: Run Web Application

```powershell
python app.py
```

Open browser and go to: **http://127.0.0.1:5000**

---

## Common Commands

### Check if CUDA is available
```powershell
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"
```

### Quick model test
```powershell
python models.py
```

### Generate visualizations
```powershell
python visualize.py
```

---

## Minimal Setup (For Demo Only)

If you want to test without training:

1. **Use a pre-trained model** (if available)
2. **Or train on a subset** by modifying `config.yaml`:
   ```yaml
   training:
     epochs: 5  # Reduce from 50
     batch_size: 16  # Reduce if memory issues
   ```

---

## Directory Structure After Setup

```
Major Project/
├── data/
│   ├── raw/                    # Downloaded dataset
│   └── processed/              # Processed images
│       ├── train/
│       ├── val/
│       └── test/
├── models/
│   └── best_resnet50.pth      # Trained model
├── results/                    # Training metrics
├── visualizations/             # Generated plots
└── uploads/                    # User uploads
```

---

## Testing the System

### 1. Test Data Preparation
```powershell
python -c "from data_preparation import DatasetManager; dm = DatasetManager(); print('Data manager initialized')"
```

### 2. Test Model Creation
```powershell
python models.py
```

### 3. Test Web Server (without model)
```powershell
python -c "from app import app; print('Flask app initialized successfully')"
```

---

## Troubleshooting Quick Fixes

### Error: Module not found
```powershell
pip install -r requirements.txt --upgrade
```

### Error: CUDA out of memory
Edit `config.yaml`:
```yaml
training:
  batch_size: 8  # Reduce this number
```

### Error: Port already in use
Edit `config.yaml`:
```yaml
server:
  port: 5001  # Change to different port
```

### Error: Dataset not found
```powershell
# Create directories manually
mkdir data\raw
mkdir data\processed
# Then download dataset manually
```

---

## Quick Test with Sample Image

After training, test with a sample:

```python
import torch
from models import create_model
from PIL import Image
import numpy as np

# Load model
model = create_model('resnet50', num_classes=2, pretrained=False)
checkpoint = torch.load('models/best_resnet50.pth', map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print("Model loaded successfully!")
print(f"Validation accuracy: {checkpoint['val_acc']:.4f}")
```

---

## Performance Optimization

### For Training:
- Use GPU if available
- Increase batch size if you have more memory
- Use mixed precision training (requires additional setup)

### For Inference:
- Use CPU for single predictions (sufficient speed)
- Use GPU for batch predictions
- Consider model quantization for faster inference

---

## Next Steps

1. ✅ Complete setup and training
2. 📊 Explore the web interface
3. 📈 Analyze training results in `results/`
4. 🎨 Check visualizations in `visualizations/`
5. 🔧 Customize `config.yaml` for your needs
6. 📚 Read full README.md for advanced features

---

## Support

If you encounter issues:
1. Check this QUICKSTART.md
2. Read README.md
3. Verify all dependencies are installed
4. Check Python version (should be 3.8+)

---

**Ready to start? Run:**
```powershell
pip install -r requirements.txt
python data_preparation.py
```
