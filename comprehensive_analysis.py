"""
Complete Medical Image Analysis Pipeline
Combines all components: analysis, training, explainability, and risk assessment
"""

import torch
import yaml
from pathlib import Path
import sys

# Import custom modules
from dataset_analysis import DatasetAnalyzer
from gradcam_explainability import visualize_prediction_with_gradcam, analyze_gradcam_regions
from risk_classification import RiskClassifier
from models import create_model
from PIL import Image
from torchvision import transforms

class ComprehensiveMedicalAnalysis:
    """Complete pipeline for medical image analysis"""
    
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.risk_classifier = None
        
        print(f"Initialized on device: {self.device}")
    
    def step1_analyze_dataset(self):
        """Step 1: Comprehensive dataset analysis"""
        print("\n" + "="*70)
        print("STEP 1: DATASET ANALYSIS")
        print("="*70)
        
        analyzer = DatasetAnalyzer()
        analyzer.analyze_dataset_structure()
        analyzer.analyze_image_properties()
        analyzer.analyze_class_characteristics()
        analyzer.identify_dataset_weaknesses()
        results = analyzer.generate_report()
        
        return results
    
    def step2_load_trained_model(self):
        """Step 2: Load pre-trained model"""
        print("\n" + "="*70)
        print("STEP 2: LOADING TRAINED MODEL")
        print("="*70)
        
        # Create model
        self.model = create_model(
            architecture='resnet50',
            num_classes=self.config['model']['num_classes'],
            pretrained=False,
            dropout=self.config['model']['dropout']
        )
        
        # Load weights
        model_path = Path('models/best_resnet50.pth')
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"✓ Model loaded successfully from {model_path}")
        print(f"  Architecture: ResNet50")
        print(f"  Device: {self.device}")
        
        # Initialize risk classifier
        self.risk_classifier = RiskClassifier(self.model, self.device)
        print("✓ Risk classifier initialized")
        
        return self.model
    
    def step3_analyze_test_image(self, image_path):
        """Step 3: Complete analysis of test image"""
        print("\n" + "="*70)
        print("STEP 3: ANALYZING TEST IMAGE")
        print("="*70)
        
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        print(f"Image: {image_path.name}")
        
        # Preprocessing function
        def preprocess_image(img_path):
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            image = Image.open(img_path).convert('RGB')
            return transform(image).unsqueeze(0)
        
        # Generate comprehensive risk assessment
        print("\n[1/3] Generating risk assessment...")
        report = self.risk_classifier.generate_detailed_report(
            image_path,
            preprocess_image,
            output_path='results/comprehensive_risk_report.json'
        )
        
        # Generate Grad-CAM visualization
        print("[2/3] Generating Grad-CAM explainability...")
        gradcam_save_path = f'visualizations/gradcam_{image_path.stem}.png'
        Path('visualizations').mkdir(exist_ok=True)
        
        gradcam_results = visualize_prediction_with_gradcam(
            self.model,
            image_path,
            self.device,
            save_path=gradcam_save_path
        )
        
        # Analyze highlighted regions
        print("[3/3] Analyzing highlighted regions...")
        region_analysis = analyze_gradcam_regions(gradcam_results['cam'])
        
        # Combine all results
        complete_results = {
            'risk_report': report,
            'gradcam_analysis': gradcam_results,
            'region_analysis': region_analysis,
            'visualizations': {
                'gradcam_path': gradcam_save_path
            }
        }
        
        return complete_results
    
    def step4_print_comprehensive_results(self, results):
        """Step 4: Print all results clearly"""
        print("\n" + "="*70)
        print("STEP 4: COMPREHENSIVE RESULTS")
        print("="*70)
        
        report = results['risk_report']
        gradcam = results['gradcam_analysis']
        regions = results['region_analysis']
        
        # Print risk assessment
        self.risk_classifier.print_report(report)
        
        # Print Grad-CAM analysis
        print("\n" + "="*70)
        print("EXPLAINABILITY: HIGHLIGHTED REGIONS")
        print("="*70)
        
        print(f"\nHighlighted Region Coverage: {regions['coverage_percentage']:.1f}% of image")
        print(f"Attention Pattern: {regions['focused_regions']}")
        print(f"Center of Attention: ({regions['center_of_attention']['x']:.2%}, {regions['center_of_attention']['y']:.2%})")
        print(f"Maximum Activation: {regions['max_activation']:.3f}")
        
        print("\nInterpretation:")
        if regions['coverage_percentage'] < 20:
            print("  - Model focuses on specific small regions")
            print("  - Suggests localized pathological features")
        elif regions['coverage_percentage'] < 50:
            print("  - Model examines moderate-sized areas")
            print("  - Indicates distributed disease markers")
        else:
            print("  - Model considers large portions of the image")
            print("  - May indicate diffuse pathology or uncertainty")
        
        print(f"\nVisualization saved to: {results['visualizations']['gradcam_path']}")
        
        # Summary
        print("\n" + "="*70)
        print("EXECUTIVE SUMMARY")
        print("="*70)
        
        risk = report['risk_assessment']
        pred = report['prediction']
        
        print(f"\n✓ Predicted Class: {pred['predicted_class']}")
        print(f"✓ Confidence Score: {pred['confidence_score']:.2%}")
        print(f"✓ Danger Probability: {risk['danger_probability']:.2%}")
        print(f"✓ Risk Level: {risk['risk_level']}")
        print(f"✓ Confidence Assessment: {risk['confidence_assessment']}")
        
        print(f"\nClinical Action:")
        print(f"  {risk['clinical_recommendation']}")
        
        if risk['requires_immediate_attention']:
            print("\n  ⚠️  URGENT: Immediate medical attention required")
        elif risk['requires_followup']:
            print("\n  ⚠️  IMPORTANT: Follow-up recommended")
        
        print("\n" + "="*70)
    
    def run_complete_pipeline(self, test_image_path):
        """Run the complete analysis pipeline"""
        print("\n" + "="*70)
        print("COMPREHENSIVE UVULAR DISEASE DETECTION PIPELINE")
        print("="*70)
        
        try:
            # Step 1: Dataset Analysis
            dataset_results = self.step1_analyze_dataset()
            
            # Step 2: Load Model
            self.step2_load_trained_model()
            
            # Step 3: Analyze Test Image
            analysis_results = self.step3_analyze_test_image(test_image_path)
            
            # Step 4: Print Results
            self.step4_print_comprehensive_results(analysis_results)
            
            print("\n" + "="*70)
            print("PIPELINE COMPLETED SUCCESSFULLY")
            print("="*70)
            print("\nAll results have been saved to:")
            print("  - results/dataset_analysis_report.json")
            print("  - results/comprehensive_risk_report.json")
            print("  - visualizations/gradcam_*.png")
            
            return {
                'dataset_analysis': dataset_results,
                'prediction_analysis': analysis_results
            }
            
        except Exception as e:
            print(f"\n❌ ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

def main():
    """Main execution"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Comprehensive Medical Image Analysis')
    parser.add_argument('--image', type=str, default='uploads/20260114_225223_download.jpg',
                       help='Path to test image')
    parser.add_argument('--skip-dataset-analysis', action='store_true',
                       help='Skip dataset analysis step')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = ComprehensiveMedicalAnalysis()
    
    if not args.skip_dataset_analysis:
        # Run complete pipeline
        results = pipeline.run_complete_pipeline(args.image)
    else:
        # Run only prediction analysis
        print("Skipping dataset analysis...")
        pipeline.step2_load_trained_model()
        analysis_results = pipeline.step3_analyze_test_image(args.image)
        pipeline.step4_print_comprehensive_results(analysis_results)

if __name__ == '__main__':
    main()
