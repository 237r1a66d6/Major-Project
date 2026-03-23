"""
Grad-CAM Implementation for Model Explainability
Generates heatmaps showing which regions triggered the model's decision
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path

class GradCAM:
    """Gradient-weighted Class Activation Mapping for CNN visualization"""
    
    def __init__(self, model, target_layer):
        """
        Args:
            model: Trained CNN model
            target_layer: Layer to extract gradients from (usually last conv layer)
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Hook to save forward pass activations"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save backward pass gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor, target_class=None):
        """
        Generate Class Activation Map
        
        Args:
            input_tensor: Input image tensor [1, C, H, W]
            target_class: Target class index (None for predicted class)
        
        Returns:
            cam: Class activation map
            predicted_class: Predicted class index
            confidence: Prediction confidence
        """
        # Forward pass
        self.model.eval()
        output = self.model(input_tensor)
        
        # Get prediction
        probabilities = F.softmax(output, dim=1)
        confidence, predicted_class = torch.max(probabilities, 1)
        
        if target_class is None:
            target_class = predicted_class.item()
        
        # Backward pass
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0][target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Generate CAM
        # Global average pooling of gradients
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        
        # Weighted combination of activation maps
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        
        # ReLU to keep only positive influences
        cam = F.relu(cam)
        
        # Normalize
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam, predicted_class.item(), confidence.item()
    
    def overlay_heatmap(self, image, cam, alpha=0.4, colormap='jet'):
        """
        Overlay CAM heatmap on original image (no OpenCV version)
        
        Args:
            image: Original image (PIL or numpy array)
            cam: Class activation map
            alpha: Transparency of heatmap
            colormap: Matplotlib colormap name
        
        Returns:
            overlayed: Image with heatmap overlay
        """
        # Convert image to numpy if PIL
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Ensure image is RGB
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=2)
        elif image.shape[2] == 4:
            image = image[:,:,:3]
        
        # Resize CAM to match image size
        h, w = image.shape[:2]
        cam_pil = Image.fromarray(np.uint8(255 * cam))
        cam_resized = np.array(cam_pil.resize((w, h), Image.BILINEAR)) / 255.0
        
        # Apply colormap using matplotlib
        cmap = cm.get_cmap(colormap)
        heatmap_rgba = cmap(cam_resized)
        heatmap = (heatmap_rgba[:, :, :3] * 255).astype(np.uint8)
        
        # Overlay
        overlayed = (heatmap * alpha + image * (1 - alpha)).astype(np.uint8)
        
        return overlayed, heatmap

def visualize_prediction_with_gradcam(model, image_path, device, save_path=None):
    """
    Complete visualization with Grad-CAM
    
    Args:
        model: Trained model
        image_path: Path to input image
        device: torch device
        save_path: Optional path to save visualization
    
    Returns:
        Dictionary with prediction results and visualizations
    """
    from torchvision import transforms
    
    # Get target layer (last conv layer of ResNet)
    # Check for standard ResNet layer4
    if hasattr(model, 'layer4'):
        target_layer = model.layer4[-1]  # Get last block
        # Find the last conv layer in the block
        if hasattr(target_layer, 'conv2'):
            target_layer = target_layer.conv2
        elif hasattr(target_layer, 'conv3'):
            target_layer = target_layer.conv3
    # Check for custom fc_layers wrapper
    elif hasattr(model, 'model') and hasattr(model.model, 'layer4'):
        target_layer = model.model.layer4[-1]
        if hasattr(target_layer, 'conv2'):
            target_layer = target_layer.conv2
        elif hasattr(target_layer, 'conv3'):
            target_layer = target_layer.conv3
    # Check for EfficientNet
    elif hasattr(model, 'features'):
        target_layer = model.features[-1]
    else:
        # Try to find any conv layer as fallback
        conv_layers = []
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                conv_layers.append(module)
        if conv_layers:
            target_layer = conv_layers[-1]
        else:
            raise ValueError("Could not find suitable conv layer for Grad-CAM")
    
    # Initialize Grad-CAM
    gradcam = GradCAM(model, target_layer)
    
    # Load and preprocess image
    original_image = Image.open(image_path).convert('RGB')
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(original_image).unsqueeze(0).to(device)
    
    # Generate CAM
    cam, predicted_class, confidence = gradcam.generate_cam(input_tensor)
    
    # Prepare original image for overlay
    original_resized = original_image.resize((224, 224))
    
    # Generate overlays
    overlayed, heatmap = gradcam.overlay_heatmap(original_resized, cam, alpha=0.4)
    
    # Class names
    class_names = ['Normal', 'Pharyngitis']
    predicted_label = class_names[predicted_class]
    danger_prob = confidence if predicted_class == 1 else (1 - confidence)
    
    # Create visualization
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # Original image
    axes[0].imshow(original_resized)
    axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Heatmap only
    axes[1].imshow(heatmap)
    axes[1].set_title('Grad-CAM Heatmap', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(overlayed)
    axes[2].set_title('Highlighted Risk Regions', fontsize=12, fontweight='bold')
    axes[2].axis('off')
    
    # Prediction info
    axes[3].axis('off')
    info_text = f"""
PREDICTION RESULTS

Predicted Class: {predicted_label}
Confidence: {confidence:.2%}
Danger Probability: {danger_prob:.2%}

Risk Level: {'HIGH RISK' if predicted_class == 1 and confidence > 0.8 else 'MODERATE RISK' if predicted_class == 1 else 'LOW RISK'}

Key Features:
- Red/Yellow regions show
  areas that triggered the
  model's decision
- Brighter = more influential
- Focus areas indicate
  pathological markers
"""
    axes[3].text(0.1, 0.5, info_text, fontsize=11, family='monospace',
                verticalalignment='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    
    plt.show()
    
    # Return results
    results = {
        'predicted_class': predicted_label,
        'predicted_index': predicted_class,
        'confidence_score': float(confidence),
        'danger_probability': float(danger_prob),
        'risk_level': 'HIGH' if (predicted_class == 1 and confidence > 0.8) else 'MODERATE' if predicted_class == 1 else 'LOW',
        'cam': cam,
        'overlayed_image': overlayed,
        'heatmap': heatmap
    }
    
    return results

def analyze_gradcam_regions(cam, threshold=0.6):
    """
    Analyze which regions are most important
    
    Args:
        cam: Class activation map
        threshold: Threshold for significant regions
    
    Returns:
        Dictionary with region analysis
    """
    # Find high-activation regions
    significant_mask = cam > threshold
    
    # Calculate statistics
    total_pixels = cam.size
    significant_pixels = np.sum(significant_mask)
    coverage = significant_pixels / total_pixels
    
    # Find center of mass
    y_coords, x_coords = np.where(significant_mask)
    if len(y_coords) > 0:
        center_y = np.mean(y_coords) / cam.shape[0]
        center_x = np.mean(x_coords) / cam.shape[1]
    else:
        center_y = center_x = 0.5
    
    analysis = {
        'coverage_percentage': float(coverage * 100),
        'center_of_attention': {'x': float(center_x), 'y': float(center_y)},
        'max_activation': float(np.max(cam)),
        'mean_activation': float(np.mean(cam)),
        'focused_regions': 'Localized' if coverage < 0.3 else 'Distributed'
    }
    
    return analysis

def main():
    """Example usage"""
    import yaml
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
    model.eval()
    
    # Example: Analyze an uploaded image
    image_path = 'uploads/20260114_225223_download.jpg'
    save_path = 'visualizations/gradcam_analysis.png'
    
    print("Generating Grad-CAM visualization...")
    results = visualize_prediction_with_gradcam(model, image_path, device, save_path)
    
    # Additional region analysis
    region_analysis = analyze_gradcam_regions(results['cam'])
    
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    print(f"Predicted Class: {results['predicted_class']}")
    print(f"Confidence Score: {results['confidence_score']:.2%}")
    print(f"Danger Probability: {results['danger_probability']:.2%}")
    print(f"Risk Level: {results['risk_level']}")
    
    print("\n" + "="*60)
    print("HIGHLIGHTED REGION ANALYSIS")
    print("="*60)
    print(f"Coverage: {region_analysis['coverage_percentage']:.1f}% of image")
    print(f"Attention Type: {region_analysis['focused_regions']}")
    print(f"Center of Attention: ({region_analysis['center_of_attention']['x']:.2f}, {region_analysis['center_of_attention']['y']:.2f})")
    print(f"Max Activation: {region_analysis['max_activation']:.3f}")

if __name__ == '__main__':
    main()
