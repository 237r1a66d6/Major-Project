# Uvular Disease Detection System
## AI-Powered Deep Learning System for Pharyngitis Detection

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![Flask](https://img.shields.io/badge/Flask-2.3%2B-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📋 Overview

This project implements an **Intelligent Deep Learning System** for automated detection, early diagnosis, and decision optimization in uvular diseases, specifically focusing on pharyngitis detection. The system leverages state-of-the-art deep learning architectures and provides a user-friendly web interface for medical image analysis.

### Key Features

- 🧠 **Multiple Deep Learning Models**: ResNet50, EfficientNet-B3, DenseNet121
- 🎯 **High Accuracy Detection**: Advanced preprocessing and augmentation techniques
- 📊 **Comprehensive Analysis**: Confidence scores, risk assessment, and detailed metrics
- 🌐 **Web Interface**: Beautiful, intuitive Flask-based web application
- 📈 **Visualization Tools**: Training metrics, attention maps, and prediction analysis
- 📝 **Prediction History**: Track and analyze past diagnoses
- ⚡ **Real-time Inference**: Fast prediction with GPU support

---

## 🏗️ Project Structure

```
Major Project/
├── data/
│   ├── raw/                    # Raw dataset (from Kaggle)
│   └── processed/              # Preprocessed and split data
│       ├── train/
│       ├── val/
│       └── test/
├── models/                     # Saved model checkpoints
├── logs/                       # Training logs
├── results/                    # Training results and metrics
├── visualizations/             # Generated visualizations
├── uploads/                    # Uploaded images for prediction
├── static/
│   ├── css/
│   │   └── style.css          # Frontend styles
│   └── js/
│       └── main.js            # Frontend JavaScript
├── templates/
│   └── index.html             # Main web interface
├── config.yaml                # Configuration file
├── requirements.txt           # Python dependencies
├── data_preparation.py        # Dataset preparation script
├── dataset.py                 # PyTorch dataset and dataloaders
├── models.py                  # Model architectures
├── train.py                   # Training script
├── app.py                     # Flask web server
├── visualize.py              # Visualization tools
└── README.md                  # This file
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (optional, but recommended)
- Kaggle account (for dataset download)

### Installation

1. **Clone or navigate to the project directory**

```powershell
cd "C:\Users\bvsri\OneDrive\Desktop\Major Project"
```

2. **Create a virtual environment (recommended)**

```powershell
python -m venv venv
.\venv\Scripts\Activate
```

3. **Install dependencies**

```powershell
pip install -r requirements.txt
```

4. **Setup Kaggle API (for dataset download)**

- Go to [Kaggle Account Settings](https://www.kaggle.com/account)
- Click "Create New API Token"
- Place the downloaded `kaggle.json` in `C:\Users\<YourUsername>\.kaggle\`

---

## 📊 Dataset Preparation

### Option 1: Automatic Download

```powershell
python data_preparation.py
```

This will:
- Download the pharyngitis dataset from Kaggle
- Preprocess all images (resize, enhance, normalize)
- Split into train/validation/test sets (70/15/15)
- Save processed data to `data/processed/`

### Option 2: Manual Download

1. Download dataset from: https://www.kaggle.com/datasets/bebeaa/pharyngitis-images-dataset
2. Extract to `data/raw/`
3. Run: `python data_preparation.py`

---

## 🎓 Training Models

### Train All Models

```powershell
python train.py
```

This will train ResNet50, EfficientNet-B3, and DenseNet121 models with:
- Automatic data augmentation
- Learning rate scheduling
- Early stopping
- Model checkpointing
- Performance visualization

### Training Configuration

Edit `config.yaml` to customize:
- Batch size
- Learning rate
- Number of epochs
- Model architectures
- Augmentation settings

### Monitor Training

Training progress is automatically saved to:
- `models/` - Best model checkpoints
- `results/` - Performance metrics (JSON)
- `visualizations/` - Training curves, confusion matrices, ROC curves
- `logs/` - Detailed training logs

---

## 🌐 Running the Web Application

### Start the Server

```powershell
python app.py
```

The server will start at: **http://127.0.0.1:5000**

### Using the Web Interface

1. **Upload Section**
   - Drag & drop or browse to select a pharyngeal image
   - Click "Analyze Image" to get predictions
   - View detailed results with confidence scores and risk assessment

2. **History Section**
   - View all past predictions
   - Track diagnosis trends

3. **Statistics Section**
   - Overview of total predictions
   - Normal vs Pharyngitis case counts
   - Average confidence scores

4. **About Section**
   - System information
   - Model details
   - Medical disclaimer

### API Endpoints

- `POST /api/predict` - Submit image for prediction
- `GET /api/history` - Get prediction history
- `GET /api/stats` - Get statistics
- `GET /api/model-info` - Get model information

---

## 📈 Model Architectures

### 1. ResNet50
- Deep residual learning
- Skip connections to prevent vanishing gradients
- Excellent for medical imaging

### 2. EfficientNet-B3
- Compound scaling method
- Balanced depth, width, and resolution
- High accuracy with fewer parameters

### 3. DenseNet121
- Dense connections between layers
- Feature reuse and gradient flow
- Effective for limited data scenarios

### Custom Enhancements
- Dropout layers for regularization
- Batch normalization
- Custom classifier heads
- Optional attention mechanisms

---

## 📊 Evaluation Metrics

The system provides comprehensive evaluation:

- **Accuracy**: Overall correctness
- **Precision**: True positive rate
- **Recall**: Sensitivity
- **F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under ROC curve
- **Confusion Matrix**: Detailed classification breakdown

---

## 🎨 Visualization Tools

### Generate Visualizations

```powershell
python visualize.py
```

Available visualizations:
- Prediction confidence plots
- Attention maps (for attention-enabled models)
- Model comparison charts
- Feature activation maps

---

## ⚙️ Configuration

### `config.yaml` Structure

```yaml
dataset:
  kaggle_dataset: "bebeaa/pharyngitis-images-dataset"
  train_split: 0.7
  val_split: 0.15
  test_split: 0.15

image:
  size: [224, 224]
  normalization:
    mean: [0.485, 0.456, 0.406]
    std: [0.229, 0.224, 0.225]

training:
  batch_size: 32
  epochs: 50
  learning_rate: 0.001
  early_stopping: 10

server:
  host: "127.0.0.1"
  port: 5000
```

---

## 🔍 Usage Examples

### Predict Single Image

```python
from models import create_model
from dataset import preprocess_image
import torch

# Load model
model = create_model('resnet50', num_classes=2, pretrained=False)
checkpoint = torch.load('models/best_resnet50.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Predict
image = preprocess_image('path/to/image.jpg')
with torch.no_grad():
    output = model(image)
    prediction = torch.argmax(output, dim=1)
    
print(f"Prediction: {'Pharyngitis' if prediction == 1 else 'Normal'}")
```

---

## 🛠️ Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size in `config.yaml`
   - Use CPU instead: Set device to 'cpu' in scripts

2. **Dataset Not Found**
   - Ensure Kaggle API is configured
   - Manually download and extract dataset to `data/raw/`

3. **Model Not Loading**
   - Verify model file exists in `models/` directory
   - Check architecture name matches saved model

4. **Web Server Not Starting**
   - Check if port 5000 is available
   - Change port in `config.yaml` if needed

---

## 📝 Best Practices

1. **Data Quality**: Use high-quality, well-lit pharyngeal images
2. **Model Selection**: Choose model based on accuracy-speed tradeoff
3. **Confidence Threshold**: Set appropriate thresholds for clinical use
4. **Regular Updates**: Retrain models with new data periodically
5. **Medical Review**: Always verify AI predictions with medical professionals

---

## ⚠️ Medical Disclaimer

**IMPORTANT**: This system is designed as a diagnostic aid tool for medical professionals. It should NOT be used as the sole basis for medical decisions. Always consult with qualified healthcare professionals for:

- Medical diagnosis
- Treatment decisions
- Patient care

The AI predictions should be considered as supplementary information to support, not replace, clinical judgment.

---

## 🔬 Technical Details

### Deep Learning Pipeline

1. **Data Preprocessing**
   - Image resizing and normalization
   - CLAHE contrast enhancement
   - Color space optimization

2. **Data Augmentation**
   - Random rotations and flips
   - Brightness/contrast adjustments
   - Gaussian noise and blur
   - Optical distortions

3. **Model Training**
   - Transfer learning from ImageNet
   - Fine-tuning with medical images
   - Cross-entropy loss optimization
   - Adam optimizer with LR scheduling

4. **Inference**
   - Softmax probability calculation
   - Confidence score generation
   - Risk level assessment

---

## 📚 References

- Pharyngitis Dataset: [Kaggle](https://www.kaggle.com/datasets/bebeaa/pharyngitis-images-dataset)
- ResNet: [Deep Residual Learning](https://arxiv.org/abs/1512.03385)
- EfficientNet: [Rethinking Model Scaling](https://arxiv.org/abs/1905.11946)
- DenseNet: [Densely Connected Networks](https://arxiv.org/abs/1608.06993)

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 👥 Authors

- **Major Project Team** - Initial work and development

---

## 🙏 Acknowledgments

- Kaggle for providing the pharyngitis dataset
- PyTorch team for the excellent deep learning framework
- Medical professionals who provided domain expertise
- Open-source community for various tools and libraries

---

## 📞 Support

For questions, issues, or suggestions:
- Open an issue on the repository
- Contact the development team
- Check documentation and troubleshooting guide

---

## 🎯 Future Enhancements

- [ ] Multi-class disease detection
- [ ] Mobile application
- [ ] Real-time video analysis
- [ ] Integration with hospital systems
- [ ] Explainable AI visualizations
- [ ] Multi-language support
- [ ] Cloud deployment
- [ ] API for third-party integration

---

**Last Updated**: January 3, 2026

**Version**: 1.0.0

---

*Built with ❤️ using Python, PyTorch, and Flask*
