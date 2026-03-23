import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import cv2
from PIL import Image
import yaml

from models import create_model

class ModelVisualizer:
    """Visualize model predictions and attention maps"""
    
    def __init__(self, model_path, architecture='resnet50', config_path='config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.architecture = architecture
        
        # Load model
        self.model = create_model(
            architecture=architecture,
            num_classes=self.config['model']['num_classes'],
            pretrained=False,
            use_attention=True
        )
        
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.viz_dir = Path(self.config['paths']['visualizations'])
        self.viz_dir.mkdir(exist_ok=True)
    
    def preprocess_image(self, image_path):
        """Preprocess image for model"""
        image = Image.open(image_path).convert('RGB')
        image = np.array(image)
        
        # Resize
        image_size = tuple(self.config['image']['size'])
        image = cv2.resize(image, image_size)
        
        # Normalize
        mean = np.array(self.config['image']['normalization']['mean'])
        std = np.array(self.config['image']['normalization']['std'])
        image = (image / 255.0 - mean) / std
        
        # To tensor
        image_tensor = torch.from_numpy(image).float()
        image_tensor = image_tensor.permute(2, 0, 1)
        image_tensor = image_tensor.unsqueeze(0)
        
        return image_tensor
    
    def visualize_prediction(self, image_path, save_path=None):
        """Visualize prediction with confidence"""
        # Load and preprocess
        original_image = Image.open(image_path).convert('RGB')
        image_tensor = self.preprocess_image(image_path).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Original image
        axes[0].imshow(original_image)
        axes[0].axis('off')
        axes[0].set_title('Original Image')
        
        # Prediction probabilities
        class_names = ['Normal', 'Pharyngitis']
        probs = probabilities[0].cpu().numpy()
        colors = ['green' if i == predicted.item() else 'red' for i in range(len(probs))]
        
        axes[1].bar(class_names, probs, color=colors, alpha=0.7)
        axes[1].set_ylabel('Probability')
        axes[1].set_title(f'Prediction: {class_names[predicted.item()]} ({confidence.item():.2%})')
        axes[1].set_ylim([0, 1])
        
        for i, prob in enumerate(probs):
            axes[1].text(i, prob + 0.02, f'{prob:.2%}', ha='center', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.viz_dir / 'prediction_visualization.png', dpi=300, bbox_inches='tight')
        
        plt.close()
        
        return predicted.item(), confidence.item()
    
    def visualize_attention(self, image_path, save_path=None):
        """Visualize attention map if model supports it"""
        if not hasattr(self.model, 'get_attention_map'):
            print("Model does not support attention visualization")
            return
        
        # Load original image
        original_image = cv2.imread(image_path)
        original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        
        # Preprocess
        image_tensor = self.preprocess_image(image_path).to(self.device)
        
        # Get attention map
        with torch.no_grad():
            attention_map = self.model.get_attention_map(image_tensor)
        
        # Process attention map
        attention_map = attention_map[0, 0].cpu().numpy()
        attention_map = cv2.resize(attention_map, (original_image.shape[1], original_image.shape[0]))
        attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
        
        # Create heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * attention_map), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Overlay
        overlay = cv2.addWeighted(original_image, 0.6, heatmap, 0.4, 0)
        
        # Visualize
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(original_image)
        axes[0].axis('off')
        axes[0].set_title('Original Image')
        
        axes[1].imshow(attention_map, cmap='jet')
        axes[1].axis('off')
        axes[1].set_title('Attention Map')
        
        axes[2].imshow(overlay)
        axes[2].axis('off')
        axes[2].set_title('Overlay')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.viz_dir / 'attention_visualization.png', dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def visualize_gradcam(self, image_path, save_path=None):
        """Visualize Grad-CAM"""
        # Load original image
        original_image = cv2.imread(image_path)
        original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        
        # Preprocess
        image_tensor = self.preprocess_image(image_path).to(self.device)
        image_tensor.requires_grad = True
        
        # Forward pass
        outputs = self.model(image_tensor)
        
        # Get target class
        _, predicted = torch.max(outputs, 1)
        
        # Backward pass
        self.model.zero_grad()
        outputs[0, predicted].backward()
        
        # Get gradients and feature maps
        # This is a simplified version - actual implementation depends on model architecture
        
        print("Grad-CAM visualization requires model-specific implementation")
        print(f"Predicted class: {predicted.item()}")

def create_comparison_visualization(model_paths, image_path, architectures):
    """Compare predictions from multiple models"""
    fig, axes = plt.subplots(1, len(model_paths) + 1, figsize=(5 * (len(model_paths) + 1), 5))
    
    # Show original image
    original_image = Image.open(image_path).convert('RGB')
    axes[0].imshow(original_image)
    axes[0].axis('off')
    axes[0].set_title('Original Image')
    
    # Predictions from each model
    class_names = ['Normal', 'Pharyngitis']
    
    for idx, (model_path, arch) in enumerate(zip(model_paths, architectures)):
        try:
            visualizer = ModelVisualizer(model_path, arch)
            
            # Get prediction
            image_tensor = visualizer.preprocess_image(image_path).to(visualizer.device)
            
            with torch.no_grad():
                outputs = visualizer.model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
            
            # Plot
            probs = probabilities[0].cpu().numpy()
            colors = ['green' if i == predicted.item() else 'red' for i in range(len(probs))]
            
            axes[idx + 1].bar(class_names, probs, color=colors, alpha=0.7)
            axes[idx + 1].set_ylabel('Probability')
            axes[idx + 1].set_title(f'{arch}\n{class_names[predicted.item()]} ({confidence.item():.2%})')
            axes[idx + 1].set_ylim([0, 1])
            
            for i, prob in enumerate(probs):
                axes[idx + 1].text(i, prob + 0.02, f'{prob:.2%}', ha='center', fontsize=8)
        
        except Exception as e:
            print(f"Error with {arch}: {e}")
    
    plt.tight_layout()
    plt.savefig('visualizations/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    # Example usage
    print("Model Visualization Tools")
    print("=" * 50)
    
    # Create visualizer
    model_path = 'models/best_resnet50.pth'
    if Path(model_path).exists():
        visualizer = ModelVisualizer(model_path)
        print("Visualizer created successfully")
    else:
        print(f"Model not found at {model_path}")
        print("Please train a model first using train.py")
