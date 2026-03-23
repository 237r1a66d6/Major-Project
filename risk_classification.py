"""
Enhanced Risk Classification System with Multiple Risk Levels
Provides detailed clinical risk assessment
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import json
from datetime import datetime

class RiskClassifier:
    """Enhanced risk classification with multiple severity levels"""
    
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()
        
        # Risk thresholds
        self.risk_thresholds = {
            'critical': 0.90,
            'high': 0.75,
            'moderate': 0.50,
            'low': 0.30
        }
    
    def classify_risk(self, probabilities, predicted_class):
        """
        Classify risk level based on probabilities
        
        Args:
            probabilities: Model output probabilities [normal_prob, pharyngitis_prob]
            predicted_class: Predicted class (0=normal, 1=pharyngitis)
        
        Returns:
            Dictionary with detailed risk assessment
        """
        normal_prob = probabilities[0]
        pharyngitis_prob = probabilities[1]
        
        # Determine risk level
        if predicted_class == 0:  # Normal
            if normal_prob >= 0.9:
                risk_level = "VERY LOW RISK"
                risk_score = 1
                risk_color = "green"
                recommendation = "No immediate concern. Routine monitoring recommended."
            elif normal_prob >= 0.75:
                risk_level = "LOW RISK"
                risk_score = 2
                risk_color = "lightgreen"
                recommendation = "Minimal concern. Monitor for symptom changes."
            else:
                risk_level = "UNCERTAIN - NEEDS REVIEW"
                risk_score = 3
                risk_color = "yellow"
                recommendation = "Inconclusive result. Clinical examination recommended."
        
        else:  # Pharyngitis
            if pharyngitis_prob >= self.risk_thresholds['critical']:
                risk_level = "CRITICAL RISK"
                risk_score = 5
                risk_color = "darkred"
                recommendation = "Immediate medical attention required. High confidence pharyngitis detection."
            elif pharyngitis_prob >= self.risk_thresholds['high']:
                risk_level = "HIGH RISK"
                risk_score = 4
                risk_color = "red"
                recommendation = "Seek medical consultation soon. Pharyngitis likely present."
            elif pharyngitis_prob >= self.risk_thresholds['moderate']:
                risk_level = "MODERATE RISK"
                risk_score = 3
                risk_color = "orange"
                recommendation = "Medical evaluation advised. Possible pharyngitis."
            else:
                risk_level = "LOW-MODERATE RISK"
                risk_score = 3
                risk_color = "yellow"
                recommendation = "Monitor symptoms closely. Consider medical consultation if symptoms persist."
        
        # Calculate danger probability
        danger_probability = pharyngitis_prob
        
        # Confidence assessment
        confidence_gap = abs(normal_prob - pharyngitis_prob)
        if confidence_gap >= 0.6:
            confidence_assessment = "HIGH CONFIDENCE"
        elif confidence_gap >= 0.3:
            confidence_assessment = "MODERATE CONFIDENCE"
        else:
            confidence_assessment = "LOW CONFIDENCE - UNCERTAIN"
        
        result = {
            'risk_level': risk_level,
            'risk_score': risk_score,
            'risk_color': risk_color,
            'danger_probability': float(danger_probability),
            'normal_probability': float(normal_prob),
            'pharyngitis_probability': float(pharyngitis_prob),
            'confidence_gap': float(confidence_gap),
            'confidence_assessment': confidence_assessment,
            'clinical_recommendation': recommendation,
            'requires_immediate_attention': risk_score >= 4,
            'requires_followup': risk_score >= 3
        }
        
        return result
    
    def generate_detailed_report(self, image_path, preprocess_func, output_path=None):
        """
        Generate comprehensive risk assessment report
        
        Args:
            image_path: Path to image
            preprocess_func: Function to preprocess image
            output_path: Optional path to save report
        
        Returns:
            Complete assessment report
        """
        # Preprocess and predict
        image_tensor = preprocess_func(image_path).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)[0]
            confidence, predicted = torch.max(probabilities, 0)
        
        predicted_class = predicted.item()
        probs = probabilities.cpu().numpy()
        
        # Risk classification
        risk_assessment = self.classify_risk(probs, predicted_class)
        
        # Build complete report
        class_names = ['Normal', 'Pharyngitis']
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'image_path': str(image_path),
            'prediction': {
                'predicted_class': class_names[predicted_class],
                'predicted_index': int(predicted_class),
                'confidence_score': float(confidence.item())
            },
            'probabilities': {
                'normal': float(probs[0]),
                'pharyngitis': float(probs[1])
            },
            'risk_assessment': risk_assessment,
            'medical_disclaimer': 'This is an AI-assisted analysis and should not replace professional medical diagnosis. Always consult a healthcare provider for medical decisions.'
        }
        
        # Save report if requested
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(exist_ok=True, parents=True)
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
        
        return report
    
    def print_report(self, report):
        """Print formatted report"""
        print("\n" + "="*60)
        print("COMPREHENSIVE RISK ASSESSMENT REPORT")
        print("="*60)
        
        print(f"\nTimestamp: {report['timestamp']}")
        print(f"Image: {Path(report['image_path']).name}")
        
        print("\n" + "-"*60)
        print("PREDICTION")
        print("-"*60)
        print(f"Predicted Class: {report['prediction']['predicted_class']}")
        print(f"Confidence Score: {report['prediction']['confidence_score']:.2%}")
        
        print("\n" + "-"*60)
        print("PROBABILITIES")
        print("-"*60)
        print(f"Normal:      {report['probabilities']['normal']:.2%}")
        print(f"Pharyngitis: {report['probabilities']['pharyngitis']:.2%}")
        
        print("\n" + "-"*60)
        print("RISK ASSESSMENT")
        print("-"*60)
        risk = report['risk_assessment']
        print(f"Risk Level: {risk['risk_level']}")
        print(f"Risk Score: {risk['risk_score']}/5")
        print(f"Danger Probability: {risk['danger_probability']:.2%}")
        print(f"Confidence Assessment: {risk['confidence_assessment']}")
        
        print("\n" + "-"*60)
        print("CLINICAL RECOMMENDATION")
        print("-"*60)
        print(f"{risk['clinical_recommendation']}")
        
        if risk['requires_immediate_attention']:
            print("\n⚠️  IMMEDIATE ATTENTION REQUIRED")
        elif risk['requires_followup']:
            print("\n⚠️  FOLLOW-UP RECOMMENDED")
        
        print("\n" + "-"*60)
        print("DISCLAIMER")
        print("-"*60)
        print(report['medical_disclaimer'])
        print("="*60 + "\n")

def main():
    """Example usage"""
    import yaml
    from PIL import Image
    from torchvision import transforms
    from models import create_model
    
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = create_model(
        architecture='resnet50',
        num_classes=2,
        pretrained=False,
        dropout=0.3
    )
    
    checkpoint = torch.load('models/best_resnet50.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    # Initialize risk classifier
    risk_classifier = RiskClassifier(model, device)
    
    # Define preprocessing function
    def preprocess_image(image_path):
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        image = Image.open(image_path).convert('RGB')
        return transform(image).unsqueeze(0)
    
    # Generate report
    image_path = 'uploads/20260114_225223_download.jpg'
    output_path = 'results/risk_assessment_report.json'
    
    print("Generating comprehensive risk assessment...")
    report = risk_classifier.generate_detailed_report(
        image_path, 
        preprocess_image,
        output_path
    )
    
    # Print report
    risk_classifier.print_report(report)
    
    print(f"\nDetailed report saved to: {output_path}")

if __name__ == '__main__':
    main()
