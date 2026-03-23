import torch
import torch.nn as nn
import torchvision.models as models
from efficientnet_pytorch import EfficientNet
import timm

class UvularDiseaseClassifier(nn.Module):
    """Base classifier with multiple architecture options"""
    
    def __init__(self, architecture='resnet50', num_classes=2, pretrained=True, dropout=0.3):
        super(UvularDiseaseClassifier, self).__init__()
        self.architecture = architecture
        self.num_classes = num_classes
        
        if architecture == 'resnet50':
            self.model = self._build_resnet(pretrained, dropout)
        elif architecture == 'efficientnet_b3':
            self.model = self._build_efficientnet(pretrained, dropout)
        elif architecture == 'densenet121':
            self.model = self._build_densenet(pretrained, dropout)
        elif architecture == 'vit_base':
            self.model = self._build_vit(pretrained, dropout)
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")
    
    def _build_resnet(self, pretrained, dropout):
        """Build ResNet50 model"""
        model = models.resnet50(pretrained=pretrained)
        num_features = model.fc.in_features
        
        # Replace final layer with custom classifier
        model.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout),
            nn.Linear(512, self.num_classes)
        )
        return model
    
    def _build_efficientnet(self, pretrained, dropout):
        """Build EfficientNet-B3 model"""
        if pretrained:
            model = EfficientNet.from_pretrained('efficientnet-b3', num_classes=self.num_classes)
        else:
            model = EfficientNet.from_name('efficientnet-b3', num_classes=self.num_classes)
        
        # Modify classifier
        num_features = model._fc.in_features
        model._fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout),
            nn.Linear(512, self.num_classes)
        )
        return model
    
    def _build_densenet(self, pretrained, dropout):
        """Build DenseNet121 model"""
        model = models.densenet121(pretrained=pretrained)
        num_features = model.classifier.in_features
        
        # Replace classifier
        model.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout),
            nn.Linear(512, self.num_classes)
        )
        return model
    
    def _build_vit(self, pretrained, dropout):
        """Build Vision Transformer model"""
        model = timm.create_model('vit_base_patch16_224', pretrained=pretrained, num_classes=self.num_classes)
        
        # Modify head
        num_features = model.head.in_features
        model.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.LayerNorm(512),
            nn.Dropout(dropout),
            nn.Linear(512, self.num_classes)
        )
        return model
    
    def forward(self, x):
        return self.model(x)

class EnsembleModel(nn.Module):
    """Ensemble of multiple models for improved prediction"""
    
    def __init__(self, models_list, num_classes=2):
        super(EnsembleModel, self).__init__()
        self.models = nn.ModuleList(models_list)
        self.num_classes = num_classes
    
    def forward(self, x):
        outputs = []
        for model in self.models:
            outputs.append(torch.softmax(model(x), dim=1))
        
        # Average predictions
        ensemble_output = torch.stack(outputs).mean(dim=0)
        return torch.log(ensemble_output + 1e-10)  # Convert back to log probabilities

class AttentionModule(nn.Module):
    """Attention mechanism for focusing on important regions"""
    
    def __init__(self, in_channels):
        super(AttentionModule, self).__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 8, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 8, 1, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        attention_weights = self.attention(x)
        return x * attention_weights

class AdvancedUvularClassifier(nn.Module):
    """Advanced classifier with attention mechanism"""
    
    def __init__(self, base_architecture='resnet50', num_classes=2, pretrained=True, dropout=0.3):
        super(AdvancedUvularClassifier, self).__init__()
        
        # Base model
        if base_architecture == 'resnet50':
            base_model = models.resnet50(pretrained=pretrained)
            self.features = nn.Sequential(*list(base_model.children())[:-2])
            feature_dim = 2048
        elif base_architecture == 'efficientnet_b3':
            base_model = EfficientNet.from_pretrained('efficientnet-b3') if pretrained else EfficientNet.from_name('efficientnet-b3')
            self.features = base_model._conv_stem
            feature_dim = 1536
        else:
            raise ValueError(f"Unsupported base architecture: {base_architecture}")
        
        # Attention module
        self.attention = AttentionModule(feature_dim)
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        # Extract features
        features = self.features(x)
        
        # Apply attention
        attended_features = self.attention(features)
        
        # Global pooling
        pooled = self.global_pool(attended_features)
        pooled = pooled.view(pooled.size(0), -1)
        
        # Classification
        output = self.classifier(pooled)
        return output
    
    def get_attention_map(self, x):
        """Get attention map for visualization"""
        features = self.features(x)
        attention_weights = self.attention.attention(features)
        return attention_weights

def create_model(architecture='resnet50', num_classes=2, pretrained=True, dropout=0.3, use_attention=False):
    """Factory function to create models"""
    if use_attention:
        return AdvancedUvularClassifier(architecture, num_classes, pretrained, dropout)
    else:
        return UvularDiseaseClassifier(architecture, num_classes, pretrained, dropout)

def create_ensemble(architectures=['resnet50', 'efficientnet_b3', 'densenet121'], num_classes=2, pretrained=True):
    """Create ensemble model"""
    models_list = []
    for arch in architectures:
        model = create_model(arch, num_classes, pretrained)
        models_list.append(model)
    return EnsembleModel(models_list, num_classes)

if __name__ == '__main__':
    # Test model creation
    print("Testing model architectures...")
    
    # Test individual models
    for arch in ['resnet50', 'efficientnet_b3', 'densenet121']:
        print(f"\nCreating {arch}...")
        model = create_model(arch, pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        output = model(x)
        print(f"Output shape: {output.shape}")
    
    # Test attention model
    print("\nCreating attention model...")
    model = create_model('resnet50', use_attention=True, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    output = model(x)
    print(f"Output shape: {output.shape}")
    
    print("\nAll models created successfully!")
