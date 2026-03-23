"""
Verification Script for Normal vs Pharyngitis Classification
This script tests the model's ability to correctly differentiate between normal and pharyngitis images.
"""

import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms
import yaml
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import json

from models import create_model

class ClassificationVerifier:
    """Verify model performance on normal vs pharyngitis classification"""
    
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.class_names = ['Normal', 'Pharyngitis']
        
        # Preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def load_model(self, model_path='models/best_resnet50.pth'):
        """Load trained model"""
        print(f"Loading model from {model_path}...")
        
        self.model = create_model(
            architecture='resnet50',
            num_classes=2,
            pretrained=False,
            dropout=0.3
        )
        
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print("✓ Model loaded successfully")
        return True
    
    def predict_image(self, image_path):
        """Predict single image"""
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        probs = probabilities[0].cpu().numpy()
        return {
            'predicted_class': predicted.item(),
            'confidence': confidence.item(),
            'probabilities': {
                'Normal': float(probs[0]),
                'Pharyngitis': float(probs[1])
            }
        }
    
    def evaluate_dataset(self, split='test'):
        """Evaluate model on test dataset"""
        print(f"\n{'='*60}")
        print(f"Evaluating {split.upper()} Dataset")
        print(f"{'='*60}\n")
        
        processed_dir = Path(self.config['dataset']['processed_dir'])
        split_dir = processed_dir / split
        
        all_predictions = []
        all_labels = []
        all_probs = []
        
        # Evaluate Normal images
        print("📁 Evaluating NORMAL images...")
        normal_dir = split_dir / 'normal'
        if normal_dir.exists():
            normal_images = list(normal_dir.glob('*'))
            normal_images = [img for img in normal_images if img.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']]
            
            for img_path in tqdm(normal_images, desc="  Normal"):
                result = self.predict_image(img_path)
                all_predictions.append(result['predicted_class'])
                all_labels.append(0)  # 0 = Normal
                all_probs.append([result['probabilities']['Normal'], result['probabilities']['Pharyngitis']])
        
        # Evaluate Pharyngitis images
        print("\n📁 Evaluating PHARYNGITIS images...")
        phar_dir = split_dir / 'pharyngitis'
        if phar_dir.exists():
            phar_images = list(phar_dir.glob('*'))
            phar_images = [img for img in phar_images if img.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']]
            
            for img_path in tqdm(phar_images, desc="  Pharyngitis"):
                result = self.predict_image(img_path)
                all_predictions.append(result['predicted_class'])
                all_labels.append(1)  # 1 = Pharyngitis
                all_probs.append([result['probabilities']['Normal'], result['probabilities']['Pharyngitis']])
        
        return np.array(all_labels), np.array(all_predictions), np.array(all_probs)
    
    def calculate_metrics(self, y_true, y_pred, y_probs):
        """Calculate classification metrics"""
        print(f"\n{'='*60}")
        print("CLASSIFICATION METRICS")
        print(f"{'='*60}\n")
        
        # Classification report
        report = classification_report(y_true, y_pred, target_names=self.class_names, digits=4)
        print(report)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        print("\nConfusion Matrix:")
        print(f"                Predicted")
        print(f"              Normal  Pharyngitis")
        print(f"Actual Normal     {cm[0][0]:3d}      {cm[0][1]:3d}")
        print(f"       Pharyngitis {cm[1][0]:3d}      {cm[1][1]:3d}")
        
        # Calculate specific metrics
        tn, fp, fn, tp = cm.ravel()
        
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # True Negative Rate
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
        
        print(f"\n{'='*60}")
        print("DETAILED METRICS")
        print(f"{'='*60}")
        print(f"Accuracy:     {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Sensitivity:  {sensitivity:.4f} ({sensitivity*100:.2f}%) - % of pharyngitis cases correctly identified")
        print(f"Specificity:  {specificity:.4f} ({specificity*100:.2f}%) - % of normal cases correctly identified")
        print(f"Precision:    {precision:.4f} ({precision*100:.2f}%) - % of predicted pharyngitis that are correct")
        print(f"F1 Score:     {f1:.4f}")
        
        # ROC AUC
        fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
        roc_auc = auc(fpr, tpr)
        print(f"ROC AUC:      {roc_auc:.4f}")
        
        return {
            'accuracy': float(accuracy),
            'sensitivity': float(sensitivity),
            'specificity': float(specificity),
            'precision': float(precision),
            'f1_score': float(f1),
            'roc_auc': float(roc_auc),
            'confusion_matrix': cm.tolist(),
            'classification_report': report
        }
    
    def analyze_misclassifications(self, y_true, y_pred):
        """Analyze misclassified samples"""
        print(f"\n{'='*60}")
        print("MISCLASSIFICATION ANALYSIS")
        print(f"{'='*60}\n")
        
        # False Positives (Normal predicted as Pharyngitis)
        false_positives = np.sum((y_true == 0) & (y_pred == 1))
        # False Negatives (Pharyngitis predicted as Normal)
        false_negatives = np.sum((y_true == 1) & (y_pred == 0))
        
        print(f"False Positives: {false_positives} (Normal images incorrectly classified as Pharyngitis)")
        print(f"False Negatives: {false_negatives} (Pharyngitis images incorrectly classified as Normal)")
        
        if false_positives > 0:
            print(f"\n⚠ {false_positives} normal images were incorrectly flagged as pharyngitis")
            print("   This may cause unnecessary concern but is safer than missing true cases")
        
        if false_negatives > 0:
            print(f"\n⚠ {false_negatives} pharyngitis images were incorrectly classified as normal")
            print("   This is more critical as it may lead to undiagnosed conditions")
    
    def plot_results(self, y_true, y_pred, y_probs, save_dir='visualizations'):
        """Plot visualization of results"""
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True)
        
        # Confusion Matrix Heatmap
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.class_names,
                    yticklabels=self.class_names)
        plt.title('Confusion Matrix - Normal vs Pharyngitis Classification')
        plt.ylabel('Actual Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # ROC Curve
        plt.figure(figsize=(8, 6))
        fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Normal vs Pharyngitis Classification')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_dir / 'roc_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Probability Distribution
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        normal_probs = y_probs[y_true == 0, 0]
        phar_probs = y_probs[y_true == 1, 1]
        plt.hist(normal_probs, bins=20, alpha=0.6, label='Normal (Actual)', color='green')
        plt.hist(phar_probs, bins=20, alpha=0.6, label='Pharyngitis (Actual)', color='red')
        plt.xlabel('Predicted Probability for True Class')
        plt.ylabel('Frequency')
        plt.title('Confidence Distribution')
        plt.legend()
        plt.grid(alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.scatter(y_probs[y_true == 0, 0], y_probs[y_true == 0, 1], 
                   alpha=0.5, label='Normal (Actual)', color='green', s=50)
        plt.scatter(y_probs[y_true == 1, 0], y_probs[y_true == 1, 1], 
                   alpha=0.5, label='Pharyngitis (Actual)', color='red', s=50)
        plt.plot([0, 1], [1, 0], 'k--', alpha=0.3, label='Decision Boundary')
        plt.xlabel('Normal Probability')
        plt.ylabel('Pharyngitis Probability')
        plt.title('Probability Space')
        plt.legend()
        plt.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_dir / 'probability_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Visualizations saved to {save_dir}/")
    
    def run_verification(self):
        """Run complete verification process"""
        print("\n🚀 Starting Classification Verification")
        print("This will test the model's ability to differentiate between normal and pharyngitis images\n")
        
        # Load model
        if not self.load_model():
            print("❌ Failed to load model")
            return
        
        # Evaluate on test set
        y_true, y_pred, y_probs = self.evaluate_dataset(split='test')
        
        # Calculate metrics
        metrics = self.calculate_metrics(y_true, y_pred, y_probs)
        
        # Analyze misclassifications
        self.analyze_misclassifications(y_true, y_pred)
        
        # Plot results
        self.plot_results(y_true, y_pred, y_probs)
        
        # Save metrics
        results_dir = Path('results')
        results_dir.mkdir(exist_ok=True)
        with open(results_dir / 'verification_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"\n{'='*60}")
        print("✅ VERIFICATION COMPLETE!")
        print(f"{'='*60}")
        print(f"\nResults saved to results/verification_metrics.json")
        print(f"Visualizations saved to visualizations/")
        
        # Interpretation
        print(f"\n{'='*60}")
        print("INTERPRETATION")
        print(f"{'='*60}")
        
        if metrics['accuracy'] >= 0.9:
            print("✅ Excellent accuracy! Model is highly reliable.")
        elif metrics['accuracy'] >= 0.8:
            print("✓ Good accuracy. Model performs well.")
        elif metrics['accuracy'] >= 0.7:
            print("⚠ Moderate accuracy. Consider retraining with more data.")
        else:
            print("❌ Low accuracy. Model needs retraining.")
        
        if metrics['sensitivity'] >= 0.85:
            print("✅ High sensitivity: Good at detecting pharyngitis cases")
        else:
            print("⚠ Lower sensitivity: May miss some pharyngitis cases")
        
        if metrics['specificity'] >= 0.85:
            print("✅ High specificity: Good at identifying normal cases")
        else:
            print("⚠ Lower specificity: May incorrectly flag normal cases")

if __name__ == "__main__":
    verifier = ClassificationVerifier()
    verifier.run_verification()
