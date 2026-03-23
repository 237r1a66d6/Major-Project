# Normal vs Pharyngitis Classification Guide

## Overview
This document explains the improvements made to ensure accurate differentiation between normal mouth images and pharyngitis images.

## Key Improvements

### 1. **Proper Data Organization**
- **Normal Images** (`no` folder): Healthy mouth images → Label 0
- **Pharyngitis Images** (`phar` folder): Infected mouth images → Label 1
- Dataset properly organized into train/val/test splits (70%/15%/15%)

### 2. **Enhanced Prediction Logic**
The system now uses intelligent thresholds for classification:

```
Normal Probability ≥ 0.50 → Classified as Normal
Pharyngitis Probability ≥ 0.55 → Classified as Pharyngitis
```

This ensures:
- Clear decision boundaries
- Reduced false positives
- Better handling of uncertain cases

### 3. **Detailed Risk Assessment**
Predictions now include comprehensive risk levels:

**For Normal Images:**
- Very Low Risk (≥90% confidence)
- Low Risk (70-90% confidence)
- Low Risk - Likely Normal (<70% confidence)

**For Pharyngitis Images:**
- High Risk (≥90% confidence)
- Moderate-High Risk (75-90% confidence)
- Moderate Risk (60-75% confidence)
- Low-Moderate Risk (<60% confidence)

## Dataset Statistics

After organization:
```
TRAIN: 230 images
   - Normal: 136 images (59.1%)
   - Pharyngitis: 94 images (40.9%)

VALIDATION: 49 images
   - Normal: 29 images (59.2%)
   - Pharyngitis: 20 images (40.8%)

TEST: 50 images
   - Normal: 30 images (60.0%)
   - Pharyngitis: 20 images (40.0%)
```

## How to Use

### Step 1: Organize Dataset (Already Done ✓)
```bash
python organize_dataset.py
```

### Step 2: Train the Model
```bash
python train.py
```
or for quick training:
```bash
python quick_train.py
```

### Step 3: Verify Classification Accuracy
```bash
python verify_classification.py
```

This will:
- Test the model on the test set
- Generate confusion matrix
- Calculate accuracy, sensitivity, specificity
- Create visualizations
- Identify any misclassifications

### Step 4: Run the Web Application
```bash
python app.py
```

Then open your browser to: http://127.0.0.1:5000

## Understanding Results

### What to Expect:
- **Normal Images**: Should be classified as "Normal" with high confidence
- **Pharyngitis Images**: Should be classified as "Pharyngitis" with clear indication

### Prediction Output Example:
```json
{
  "prediction": "Pharyngitis",
  "confidence": 0.87,
  "probabilities": {
    "Normal": 0.13,
    "Pharyngitis": 0.87
  },
  "risk_assessment": {
    "risk_level": "Moderate-High Risk - Likely Pharyngitis"
  }
}
```

## Classification Logic

The system uses a two-stage classification:

1. **Model Prediction**: Neural network outputs probabilities for both classes
2. **Intelligent Thresholding**: 
   - Applies minimum confidence thresholds
   - Handles uncertain cases gracefully
   - Provides detailed logging for transparency

### Example Flow:
```
Input Image → Model → [Normal: 0.35, Pharyngitis: 0.65]
                ↓
    Pharyngitis prob (0.65) ≥ 0.55 threshold
                ↓
    ✓ Classification: Pharyngitis
    Confidence: 65%
    Risk: Moderate Risk
```

## Key Files

1. **organize_dataset.py**: Organizes data with correct labels
2. **verify_classification.py**: Tests model accuracy
3. **app.py**: Web application with improved prediction logic
4. **dataset.py**: Handles data loading with proper labeling
5. **models.py**: Neural network architectures

## Important Notes

### Label Mapping:
- **0 = Normal** (healthy mouth)
- **1 = Pharyngitis** (infected mouth)

### Folder Structure:
```
data/
├── normal/
│   └── Pharyngitis_dataset/
│       ├── train/
│       │   ├── no/          ← Normal images
│       │   └── phar/        ← Pharyngitis images
│       └── test/
│           ├── no/          ← Normal images
│           └── phar/        ← Pharyngitis images
└── processed/               ← Organized dataset
    ├── train/
    │   ├── normal/
    │   └── pharyngitis/
    ├── val/
    │   ├── normal/
    │   └── pharyngitis/
    └── test/
        ├── normal/
        └── pharyngitis/
```

## Verification Metrics

After running `verify_classification.py`, you'll see:

- **Accuracy**: Overall correct predictions
- **Sensitivity**: % of pharyngitis cases correctly identified
- **Specificity**: % of normal cases correctly identified
- **Precision**: % of predicted pharyngitis that are actually pharyngitis
- **F1 Score**: Balance between precision and sensitivity
- **ROC AUC**: Overall model performance (closer to 1.0 is better)

### Target Metrics:
- Accuracy: ≥85%
- Sensitivity: ≥80% (important for catching pharyngitis)
- Specificity: ≥85% (important to avoid false alarms)

## Troubleshooting

### If model confuses normal and pharyngitis:
1. Check if dataset is organized correctly: `python organize_dataset.py`
2. Retrain the model: `python train.py`
3. Verify with test script: `python verify_classification.py`

### If predictions seem inconsistent:
1. Check confidence scores - low confidence indicates uncertainty
2. Review the Grad-CAM visualization to see what the model focuses on
3. Consider if the image quality is sufficient

### If you need to retrain:
```bash
# Option 1: Full training
python train.py

# Option 2: Quick training (fewer epochs)
python quick_train.py
```

## Next Steps

1. ✅ Dataset organized with correct labels
2. ⏭️ Train/retrain the model
3. ⏭️ Verify classification accuracy
4. ⏭️ Deploy and test with web interface

## Questions?

- Check console output during prediction for detailed analysis
- Review `prediction_history.json` for past predictions
- Check `results/verification_metrics.json` for model performance
- View `visualizations/` for confusion matrix and probability distributions
