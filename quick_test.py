"""
Quick Test Script for Normal vs Pharyngitis Classification
Test individual images to verify correct classification
"""

import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms
import yaml
import sys

from models import create_model

class QuickTester:
    """Quick tester for individual images"""
    
    def __init__(self):
        with open('config.yaml', 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def load_model(self):
        """Load the trained model"""
        model_path = Path('models/best_resnet50.pth')
        
        if not model_path.exists():
            print("❌ Model not found! Please train the model first:")
            print("   python train.py")
            return False
        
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
        
        print("✓ Model loaded successfully\n")
        return True
    
    def predict_image(self, image_path):
        """Predict a single image"""
        print(f"\n{'='*60}")
        print(f"Testing: {Path(image_path).name}")
        print(f"{'='*60}")
        
        # Load and preprocess
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
        
        # Get probabilities
        probs = probabilities[0].cpu().numpy()
        normal_prob = float(probs[0])
        pharyngitis_prob = float(probs[1])
        
        # Display results
        print(f"\n📊 Prediction Probabilities:")
        print(f"   Normal:      {normal_prob:.4f} ({normal_prob*100:.2f}%)")
        print(f"   Pharyngitis: {pharyngitis_prob:.4f} ({pharyngitis_prob*100:.2f}%)")
        
        # Apply thresholds
        PHARYNGITIS_THRESHOLD = 0.55
        NORMAL_THRESHOLD = 0.50
        
        print(f"\n🔍 Classification Decision:")
        if pharyngitis_prob >= PHARYNGITIS_THRESHOLD:
            prediction = "Pharyngitis"
            confidence = pharyngitis_prob
            print(f"   ✓ PHARYNGITIS detected")
            print(f"   Confidence: {confidence*100:.2f}%")
            print(f"   (Pharyngitis probability {pharyngitis_prob:.4f} ≥ threshold {PHARYNGITIS_THRESHOLD})")
        elif normal_prob >= NORMAL_THRESHOLD:
            prediction = "Normal"
            confidence = normal_prob
            print(f"   ✓ NORMAL (healthy) detected")
            print(f"   Confidence: {confidence*100:.2f}%")
            print(f"   (Normal probability {normal_prob:.4f} ≥ threshold {NORMAL_THRESHOLD})")
        else:
            # Uncertain case
            if pharyngitis_prob > normal_prob:
                prediction = "Pharyngitis (Low Confidence)"
                confidence = pharyngitis_prob
                print(f"   ⚠ Uncertain - leaning towards PHARYNGITIS")
                print(f"   Confidence: {confidence*100:.2f}%")
            else:
                prediction = "Normal (Low Confidence)"
                confidence = normal_prob
                print(f"   ⚠ Uncertain - leaning towards NORMAL")
                print(f"   Confidence: {confidence*100:.2f}%")
        
        # Risk assessment
        print(f"\n🏥 Risk Assessment:")
        if "Normal" in prediction:
            if confidence >= 0.9:
                risk = "Very Low Risk - Healthy"
            elif confidence >= 0.7:
                risk = "Low Risk - Normal"
            else:
                risk = "Low Risk - Likely Normal"
        else:
            if confidence >= 0.9:
                risk = "High Risk - Strong Pharyngitis Indication"
            elif confidence >= 0.75:
                risk = "Moderate-High Risk - Likely Pharyngitis"
            elif confidence >= 0.6:
                risk = "Moderate Risk - Possible Pharyngitis"
            else:
                risk = "Low-Moderate Risk - Uncertain"
        print(f"   {risk}")
        
        print(f"\n{'='*60}\n")
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'normal_prob': normal_prob,
            'pharyngitis_prob': pharyngitis_prob,
            'risk': risk
        }
    
    def test_samples(self):
        """Test sample images from test set"""
        processed_dir = Path(self.config['dataset']['processed_dir'])
        test_dir = processed_dir / 'test'
        
        print("\n🧪 Testing Sample Images from Test Set")
        print("="*60)
        
        # Test some normal images
        normal_dir = test_dir / 'normal'
        if normal_dir.exists():
            normal_images = list(normal_dir.glob('*'))[:3]  # Test first 3
            print(f"\n📁 Testing NORMAL images:")
            for img_path in normal_images:
                result = self.predict_image(str(img_path))
                if "Normal" in result['prediction']:
                    print(f"   ✅ Correctly classified as Normal")
                else:
                    print(f"   ❌ Misclassified as {result['prediction']}")
        
        # Test some pharyngitis images
        phar_dir = test_dir / 'pharyngitis'
        if phar_dir.exists():
            phar_images = list(phar_dir.glob('*'))[:3]  # Test first 3
            print(f"\n📁 Testing PHARYNGITIS images:")
            for img_path in phar_images:
                result = self.predict_image(str(img_path))
                if "Pharyngitis" in result['prediction']:
                    print(f"   ✅ Correctly classified as Pharyngitis")
                else:
                    print(f"   ❌ Misclassified as {result['prediction']}")
    
    def run(self, image_path=None):
        """Run the quick test"""
        print("\n🚀 Quick Classification Tester")
        print("Test individual images or sample from test set\n")
        
        # Load model
        if not self.load_model():
            return
        
        if image_path:
            # Test specific image
            if Path(image_path).exists():
                self.predict_image(image_path)
            else:
                print(f"❌ Image not found: {image_path}")
        else:
            # Test samples from test set
            self.test_samples()

if __name__ == "__main__":
    tester = QuickTester()
    
    # Check if image path provided as command line argument
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        tester.run(image_path)
    else:
        # Test samples from test set
        tester.run()
