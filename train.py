import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import yaml
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve
import seaborn as sns
from datetime import datetime

from models import create_model
from dataset import get_data_loaders

class Trainer:
    """Training and evaluation pipeline"""
    
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Create directories
        self.models_dir = Path(self.config['paths']['models'])
        self.logs_dir = Path(self.config['paths']['logs'])
        self.results_dir = Path(self.config['paths']['results'])
        self.viz_dir = Path(self.config['paths']['visualizations'])
        
        for directory in [self.models_dir, self.logs_dir, self.results_dir, self.viz_dir]:
            directory.mkdir(parents=True, exist_ok=True)
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }
    
    def train_model(self, architecture='resnet50', use_attention=False):
        """Train a model"""
        print(f"\n{'='*50}")
        print(f"Training {architecture} model")
        print(f"{'='*50}\n")
        
        # Load data
        train_loader, val_loader, test_loader = get_data_loaders()
        
        # Create model
        model = create_model(
            architecture=architecture,
            num_classes=self.config['model']['num_classes'],
            pretrained=self.config['model']['pretrained'],
            dropout=self.config['model']['dropout'],
            use_attention=use_attention
        )
        model = model.to(self.device)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            model.parameters(),
            lr=self.config['training']['learning_rate']
        )
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            patience=self.config['training']['patience'],
            factor=0.5,
            verbose=True
        )
        
        # Training loop
        best_val_acc = 0.0
        patience_counter = 0
        
        for epoch in range(self.config['training']['epochs']):
            print(f"\nEpoch {epoch + 1}/{self.config['training']['epochs']}")
            
            # Train
            train_loss, train_acc = self._train_epoch(model, train_loader, criterion, optimizer)
            
            # Validate
            val_loss, val_acc = self._validate(model, val_loader, criterion)
            
            # Update scheduler
            scheduler.step(val_loss)
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(optimizer.param_groups[0]['lr'])
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                
                model_path = self.models_dir / f"best_{architecture}.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'architecture': architecture
                }, model_path)
                print(f"✓ Saved best model with val_acc: {val_acc:.4f}")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= self.config['training']['early_stopping']:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break
        
        # Load best model for testing
        checkpoint = torch.load(self.models_dir / f"best_{architecture}.pth")
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Test
        test_results = self._test(model, test_loader)
        
        # Save results
        results = {
            'architecture': architecture,
            'best_val_acc': float(best_val_acc),
            'test_results': test_results,
            'history': {k: [float(v) for v in vals] for k, vals in self.history.items()}
        }
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(self.results_dir / f"results_{architecture}_{timestamp}.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        # Plot training history
        self._plot_history(architecture)
        
        return model, results
    
    def _train_epoch(self, model, loader, criterion, optimizer):
        """Train for one epoch"""
        model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        progress_bar = tqdm(loader, desc="Training")
        for images, labels in progress_bar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Track metrics
            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            progress_bar.set_postfix({'loss': loss.item()})
        
        epoch_loss = running_loss / len(loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        
        return epoch_loss, epoch_acc
    
    def _validate(self, model, loader, criterion):
        """Validate model"""
        model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_loss = running_loss / len(loader)
        val_acc = accuracy_score(all_labels, all_preds)
        
        return val_loss, val_acc
    
    def _test(self, model, loader):
        """Test model and compute detailed metrics"""
        model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for images, labels in tqdm(loader, desc="Testing"):
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = model(images)
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        # Compute metrics
        results = {
            'accuracy': float(accuracy_score(all_labels, all_preds)),
            'precision': float(precision_score(all_labels, all_preds, average='weighted')),
            'recall': float(recall_score(all_labels, all_preds, average='weighted')),
            'f1_score': float(f1_score(all_labels, all_preds, average='weighted')),
            'auc_roc': float(roc_auc_score(all_labels, all_probs[:, 1]))
        }
        
        print(f"\n{'='*50}")
        print("Test Results:")
        print(f"{'='*50}")
        for metric, value in results.items():
            print(f"{metric.capitalize()}: {value:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        self._plot_confusion_matrix(cm)
        
        # ROC curve
        self._plot_roc_curve(all_labels, all_probs[:, 1])
        
        return results
    
    def _plot_history(self, architecture):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        axes[0].plot(self.history['train_loss'], label='Train Loss')
        axes[0].plot(self.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Accuracy plot
        axes[1].plot(self.history['train_acc'], label='Train Accuracy')
        axes[1].plot(self.history['val_acc'], label='Val Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(self.viz_dir / f'training_history_{architecture}.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_confusion_matrix(self, cm):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Normal', 'Pharyngitis'],
                    yticklabels=['Normal', 'Pharyngitis'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(self.viz_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_roc_curve(self, labels, probs):
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(labels, probs)
        auc = roc_auc_score(labels, probs)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(self.viz_dir / 'roc_curve.png', dpi=300, bbox_inches='tight')
        plt.close()

def train_all_models():
    """Train all model architectures"""
    trainer = Trainer()
    
    architectures = ['resnet50', 'efficientnet_b3', 'densenet121']
    results_summary = {}
    
    for arch in architectures:
        try:
            print(f"\n{'#'*60}")
            print(f"Training {arch.upper()}")
            print(f"{'#'*60}")
            
            model, results = trainer.train_model(arch)
            results_summary[arch] = results['test_results']
            
            # Reset history for next model
            trainer.history = {k: [] for k in trainer.history.keys()}
            
        except Exception as e:
            print(f"Error training {arch}: {e}")
            continue
    
    # Save summary
    with open(trainer.results_dir / 'all_models_summary.json', 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    # Print comparison
    print(f"\n{'='*60}")
    print("Model Comparison")
    print(f"{'='*60}")
    for arch, metrics in results_summary.items():
        print(f"\n{arch.upper()}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")

if __name__ == '__main__':
    train_all_models()
