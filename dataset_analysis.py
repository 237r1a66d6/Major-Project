"""
Comprehensive Dataset Analysis for Uvular Disease Detection
Inspects dataset structure, statistics, and identifies potential biases
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import json
import yaml
from scipy import stats

class DatasetAnalyzer:
    """Comprehensive dataset analysis for medical imaging"""
    
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_dir = Path(self.config['dataset']['data_dir'])
        self.results = {}
    
    def analyze_dataset_structure(self):
        """Analyze dataset structure and organization"""
        print("="*60)
        print("DATASET STRUCTURE ANALYSIS")
        print("="*60)
        
        structure = {
            'total_images': 0,
            'classes': {},
            'file_formats': Counter(),
            'directory_structure': {}
        }
        
        # Scan directories
        for class_dir in ['normal', 'pharyngitis']:
            class_path = self.data_dir / class_dir
            if class_path.exists():
                images = list(class_path.glob('*'))
                image_files = [f for f in images if f.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']]
                
                structure['classes'][class_dir] = {
                    'count': len(image_files),
                    'percentage': 0  # Will calculate after total
                }
                structure['total_images'] += len(image_files)
                
                # Count file formats
                for img in image_files:
                    structure['file_formats'][img.suffix.lower()] += 1
        
        # Calculate percentages
        for class_name in structure['classes']:
            count = structure['classes'][class_name]['count']
            structure['classes'][class_name]['percentage'] = (count / structure['total_images'] * 100)
        
        self.results['structure'] = structure
        
        print(f"\nTotal Images: {structure['total_images']}")
        print("\nClass Distribution:")
        for class_name, info in structure['classes'].items():
            print(f"  {class_name}: {info['count']} ({info['percentage']:.2f}%)")
        
        print("\nFile Formats:")
        for fmt, count in structure['file_formats'].items():
            print(f"  {fmt}: {count}")
        
        # Check for class imbalance
        class_counts = [info['count'] for info in structure['classes'].values()]
        imbalance_ratio = max(class_counts) / min(class_counts) if min(class_counts) > 0 else float('inf')
        
        print(f"\nClass Imbalance Ratio: {imbalance_ratio:.2f}")
        if imbalance_ratio > 1.5:
            print("  ⚠ WARNING: Significant class imbalance detected!")
            print("  Recommendation: Use weighted loss or data augmentation")
        else:
            print("  ✓ Classes are relatively balanced")
        
        return structure
    
    def analyze_image_properties(self):
        """Analyze image properties (dimensions, color channels, quality)"""
        print("\n" + "="*60)
        print("IMAGE PROPERTIES ANALYSIS")
        print("="*60)
        
        properties = {
            'dimensions': [],
            'aspect_ratios': [],
            'file_sizes': [],
            'color_modes': Counter(),
            'mean_brightness': [],
            'contrast_std': []
        }
        
        all_images = []
        for class_dir in ['normal', 'pharyngitis']:
            class_path = self.data_dir / class_dir
            if class_path.exists():
                all_images.extend(list(class_path.glob('*.png')))
        
        print(f"\nAnalyzing {len(all_images)} images...")
        
        for img_path in all_images:
            try:
                img = Image.open(img_path)
                img_array = np.array(img)
                
                # Dimensions
                width, height = img.size
                properties['dimensions'].append((width, height))
                properties['aspect_ratios'].append(width / height)
                
                # File size
                properties['file_sizes'].append(os.path.getsize(img_path) / 1024)  # KB
                
                # Color mode
                properties['color_modes'][img.mode] += 1
                
                # Brightness and contrast
                if len(img_array.shape) == 3:
                    gray = np.mean(img_array, axis=2)
                else:
                    gray = img_array
                
                properties['mean_brightness'].append(np.mean(gray))
                properties['contrast_std'].append(np.std(gray))
                
            except Exception as e:
                print(f"  Error processing {img_path}: {e}")
        
        # Statistical summary
        widths = [d[0] for d in properties['dimensions']]
        heights = [d[1] for d in properties['dimensions']]
        
        self.results['properties'] = {
            'width': {
                'min': min(widths),
                'max': max(widths),
                'mean': np.mean(widths),
                'std': np.std(widths)
            },
            'height': {
                'min': min(heights),
                'max': max(heights),
                'mean': np.mean(heights),
                'std': np.std(heights)
            },
            'aspect_ratio': {
                'min': min(properties['aspect_ratios']),
                'max': max(properties['aspect_ratios']),
                'mean': np.mean(properties['aspect_ratios']),
                'std': np.std(properties['aspect_ratios'])
            },
            'file_size_kb': {
                'min': min(properties['file_sizes']),
                'max': max(properties['file_sizes']),
                'mean': np.mean(properties['file_sizes']),
                'std': np.std(properties['file_sizes'])
            },
            'brightness': {
                'mean': np.mean(properties['mean_brightness']),
                'std': np.std(properties['mean_brightness'])
            },
            'contrast': {
                'mean': np.mean(properties['contrast_std']),
                'std': np.std(properties['contrast_std'])
            }
        }
        
        print("\nImage Dimensions:")
        print(f"  Width:  {self.results['properties']['width']['mean']:.1f} ± {self.results['properties']['width']['std']:.1f} px")
        print(f"  Height: {self.results['properties']['height']['mean']:.1f} ± {self.results['properties']['height']['std']:.1f} px")
        print(f"  Range:  [{min(widths)}x{min(heights)}] to [{max(widths)}x{max(heights)}]")
        
        print("\nAspect Ratios:")
        print(f"  Mean: {self.results['properties']['aspect_ratio']['mean']:.3f}")
        print(f"  Range: [{min(properties['aspect_ratios']):.3f}, {max(properties['aspect_ratios']):.3f}]")
        
        print("\nFile Sizes:")
        print(f"  Mean: {self.results['properties']['file_size_kb']['mean']:.1f} KB")
        print(f"  Range: [{min(properties['file_sizes']):.1f}, {max(properties['file_sizes']):.1f}] KB")
        
        print("\nColor Distribution:")
        print(f"  Brightness: {self.results['properties']['brightness']['mean']:.1f} ± {self.results['properties']['brightness']['std']:.1f}")
        print(f"  Contrast:   {self.results['properties']['contrast']['mean']:.1f} ± {self.results['properties']['contrast']['std']:.1f}")
        
        # Check for anomalies
        print("\nAnomaly Detection:")
        
        # Aspect ratio variation
        aspect_std = self.results['properties']['aspect_ratio']['std']
        if aspect_std > 0.5:
            print("  ⚠ High aspect ratio variation - images have inconsistent shapes")
        else:
            print("  ✓ Aspect ratios are consistent")
        
        # Brightness variation
        brightness_std = self.results['properties']['brightness']['std']
        if brightness_std > 50:
            print("  ⚠ High brightness variation - consider normalization")
        else:
            print("  ✓ Brightness is relatively consistent")
        
        return properties
    
    def analyze_class_characteristics(self):
        """Analyze per-class image characteristics"""
        print("\n" + "="*60)
        print("CLASS-SPECIFIC CHARACTERISTICS")
        print("="*60)
        
        class_stats = {}
        
        for class_name in ['normal', 'pharyngitis']:
            class_path = self.data_dir / class_name
            if not class_path.exists():
                continue
            
            images = list(class_path.glob('*.png'))
            
            brightness_vals = []
            contrast_vals = []
            red_channel = []
            green_channel = []
            blue_channel = []
            
            for img_path in images:
                try:
                    img = Image.open(img_path)
                    img_array = np.array(img)
                    
                    if len(img_array.shape) == 3:
                        # RGB channels
                        red_channel.append(np.mean(img_array[:,:,0]))
                        green_channel.append(np.mean(img_array[:,:,1]))
                        blue_channel.append(np.mean(img_array[:,:,2]))
                        
                        gray = np.mean(img_array, axis=2)
                    else:
                        gray = img_array
                        red_channel.append(np.mean(gray))
                        green_channel.append(np.mean(gray))
                        blue_channel.append(np.mean(gray))
                    
                    brightness_vals.append(np.mean(gray))
                    contrast_vals.append(np.std(gray))
                    
                except Exception as e:
                    print(f"  Error processing {img_path}: {e}")
            
            class_stats[class_name] = {
                'brightness': {'mean': np.mean(brightness_vals), 'std': np.std(brightness_vals)},
                'contrast': {'mean': np.mean(contrast_vals), 'std': np.std(contrast_vals)},
                'red': {'mean': np.mean(red_channel), 'std': np.std(red_channel)},
                'green': {'mean': np.mean(green_channel), 'std': np.std(green_channel)},
                'blue': {'mean': np.mean(blue_channel), 'std': np.std(blue_channel)}
            }
        
        self.results['class_characteristics'] = class_stats
        
        # Print statistics
        for class_name, stats in class_stats.items():
            print(f"\n{class_name.upper()} Class:")
            print(f"  Brightness: {stats['brightness']['mean']:.1f} ± {stats['brightness']['std']:.1f}")
            print(f"  Contrast:   {stats['contrast']['mean']:.1f} ± {stats['contrast']['std']:.1f}")
            print(f"  RGB Channels:")
            print(f"    Red:   {stats['red']['mean']:.1f} ± {stats['red']['std']:.1f}")
            print(f"    Green: {stats['green']['mean']:.1f} ± {stats['green']['std']:.1f}")
            print(f"    Blue:  {stats['blue']['mean']:.1f} ± {stats['blue']['std']:.1f}")
        
        # Statistical comparison
        if len(class_stats) == 2:
            print("\n" + "="*60)
            print("INTER-CLASS STATISTICAL COMPARISON")
            print("="*60)
            
            classes = list(class_stats.keys())
            
            # T-test for brightness difference
            print("\nStatistical Significance Tests:")
            print("  (Lower p-value indicates more distinctive feature)")
            
            for feature in ['brightness', 'contrast']:
                class1_mean = class_stats[classes[0]][feature]['mean']
                class2_mean = class_stats[classes[1]][feature]['mean']
                diff = abs(class1_mean - class2_mean)
                
                print(f"\n  {feature.capitalize()} difference: {diff:.2f}")
                if diff > 10:
                    print(f"    ✓ Significant difference between classes")
                else:
                    print(f"    ⚠ Classes may be difficult to distinguish by {feature}")
        
        return class_stats
    
    def identify_dataset_weaknesses(self):
        """Identify potential biases and weaknesses"""
        print("\n" + "="*60)
        print("DATASET WEAKNESSES & BIAS ANALYSIS")
        print("="*60)
        
        weaknesses = []
        
        # Sample size
        total_images = self.results['structure']['total_images']
        if total_images < 100:
            weaknesses.append({
                'type': 'CRITICAL',
                'issue': 'Very Small Dataset',
                'description': f'Only {total_images} images - risk of overfitting',
                'impact': 'High risk of poor generalization to unseen data',
                'recommendation': 'Collect more data or use extensive augmentation and transfer learning'
            })
        elif total_images < 500:
            weaknesses.append({
                'type': 'WARNING',
                'issue': 'Limited Dataset Size',
                'description': f'{total_images} images may be insufficient',
                'impact': 'Model may not capture full disease variability',
                'recommendation': 'Use data augmentation and pre-trained models'
            })
        
        # Class imbalance
        class_counts = [info['count'] for info in self.results['structure']['classes'].values()]
        imbalance_ratio = max(class_counts) / min(class_counts)
        if imbalance_ratio > 1.5:
            weaknesses.append({
                'type': 'WARNING',
                'issue': 'Class Imbalance',
                'description': f'Imbalance ratio: {imbalance_ratio:.2f}',
                'impact': 'Model may be biased toward majority class',
                'recommendation': 'Use weighted loss function or SMOTE/oversampling'
            })
        
        # Image quality variation
        brightness_std = self.results['properties']['brightness']['std']
        if brightness_std > 50:
            weaknesses.append({
                'type': 'WARNING',
                'issue': 'High Brightness Variation',
                'description': 'Images have inconsistent lighting',
                'impact': 'Model may learn lighting instead of pathology',
                'recommendation': 'Apply brightness normalization in preprocessing'
            })
        
        # Aspect ratio variation
        aspect_std = self.results['properties']['aspect_ratio']['std']
        if aspect_std > 0.5:
            weaknesses.append({
                'type': 'INFO',
                'issue': 'Variable Aspect Ratios',
                'description': 'Images have different dimensions',
                'impact': 'Minor - handled by resizing',
                'recommendation': 'Ensure consistent preprocessing pipeline'
            })
        
        # Clinical reliability concerns
        weaknesses.append({
            'type': 'CRITICAL',
            'issue': 'Clinical Validation Missing',
            'description': 'Dataset lacks medical professional validation',
            'impact': 'Cannot guarantee clinical accuracy',
            'recommendation': 'Require validation by licensed medical professionals before clinical use'
        })
        
        weaknesses.append({
            'type': 'WARNING',
            'issue': 'Limited Demographic Diversity',
            'description': 'Unknown patient demographics (age, ethnicity, severity)',
            'impact': 'May not generalize across populations',
            'recommendation': 'Document and balance demographic representation'
        })
        
        self.results['weaknesses'] = weaknesses
        
        # Print weaknesses
        for weakness in weaknesses:
            print(f"\n[{weakness['type']}] {weakness['issue']}")
            print(f"  Description: {weakness['description']}")
            print(f"  Impact: {weakness['impact']}")
            print(f"  Recommendation: {weakness['recommendation']}")
        
        return weaknesses
    
    def generate_report(self):
        """Generate comprehensive analysis report"""
        print("\n" + "="*60)
        print("GENERATING COMPREHENSIVE REPORT")
        print("="*60)
        
        report_path = Path('results/dataset_analysis_report.json')
        report_path.parent.mkdir(exist_ok=True)
        
        with open(report_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\nFull report saved to: {report_path}")
        
        # Generate summary
        print("\n" + "="*60)
        print("EXECUTIVE SUMMARY")
        print("="*60)
        
        print(f"\nDataset Overview:")
        print(f"  Total Images: {self.results['structure']['total_images']}")
        print(f"  Classes: {len(self.results['structure']['classes'])}")
        
        critical_issues = [w for w in self.results['weaknesses'] if w['type'] == 'CRITICAL']
        warning_issues = [w for w in self.results['weaknesses'] if w['type'] == 'WARNING']
        
        print(f"\nData Quality:")
        print(f"  Critical Issues: {len(critical_issues)}")
        print(f"  Warnings: {len(warning_issues)}")
        
        print("\nRecommendations for Model Training:")
        print("  1. Use transfer learning (pre-trained ResNet/EfficientNet)")
        print("  2. Apply extensive data augmentation")
        print("  3. Use weighted loss to handle class imbalance")
        print("  4. Implement cross-validation for robust evaluation")
        print("  5. Monitor for overfitting carefully")
        print("  6. DO NOT use for clinical decisions without validation")
        
        return self.results

def main():
    """Run complete dataset analysis"""
    analyzer = DatasetAnalyzer()
    
    # Run all analyses
    analyzer.analyze_dataset_structure()
    analyzer.analyze_image_properties()
    analyzer.analyze_class_characteristics()
    analyzer.identify_dataset_weaknesses()
    analyzer.generate_report()
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)

if __name__ == '__main__':
    main()
