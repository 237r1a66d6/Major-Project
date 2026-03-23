"""
Utility script to verify setup and system requirements
"""

import sys
import importlib.util

def check_python_version():
    """Check Python version"""
    version = sys.version_info
    print(f"Python Version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        return False
    else:
        print("✅ Python version is compatible")
        return True

def check_package(package_name, display_name=None):
    """Check if a package is installed"""
    if display_name is None:
        display_name = package_name
    
    spec = importlib.util.find_spec(package_name)
    if spec is None:
        print(f"❌ {display_name} is not installed")
        return False
    else:
        try:
            module = importlib.import_module(package_name)
            version = getattr(module, '__version__', 'Unknown')
            print(f"✅ {display_name} {version}")
            return True
        except:
            print(f"⚠️  {display_name} installed but version unknown")
            return True

def check_cuda():
    """Check CUDA availability"""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ CUDA is available")
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA Version: {torch.version.cuda}")
            return True
        else:
            print("⚠️  CUDA is not available (will use CPU)")
            return False
    except:
        print("❌ Cannot check CUDA")
        return False

def check_directories():
    """Check if required directories exist"""
    from pathlib import Path
    
    required_dirs = [
        'data/raw',
        'data/processed',
        'models',
        'logs',
        'results',
        'visualizations',
        'uploads',
        'static/css',
        'static/js',
        'templates'
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"✅ {dir_path}")
        else:
            print(f"❌ {dir_path} (will be created)")
            path.mkdir(parents=True, exist_ok=True)
            all_exist = False
    
    return all_exist

def check_files():
    """Check if required files exist"""
    from pathlib import Path
    
    required_files = [
        'config.yaml',
        'requirements.txt',
        'data_preparation.py',
        'dataset.py',
        'models.py',
        'train.py',
        'app.py',
        'visualize.py',
        'templates/index.html',
        'static/css/style.css',
        'static/js/main.js'
    ]
    
    all_exist = True
    for file_path in required_files:
        path = Path(file_path)
        if path.exists():
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path} is missing")
            all_exist = False
    
    return all_exist

def main():
    """Run all checks"""
    print("=" * 60)
    print("Uvular Disease Detection System - Setup Verification")
    print("=" * 60)
    
    print("\n[1] Checking Python Version...")
    python_ok = check_python_version()
    
    print("\n[2] Checking Required Packages...")
    packages = [
        ('torch', 'PyTorch'),
        ('torchvision', 'TorchVision'),
        ('tensorflow', 'TensorFlow'),
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('PIL', 'Pillow'),
        ('cv2', 'OpenCV'),
        ('sklearn', 'scikit-learn'),
        ('albumentations', 'Albumentations'),
        ('matplotlib', 'Matplotlib'),
        ('seaborn', 'Seaborn'),
        ('flask', 'Flask'),
        ('yaml', 'PyYAML')
    ]
    
    packages_ok = all(check_package(pkg, name) for pkg, name in packages)
    
    print("\n[3] Checking CUDA/GPU...")
    cuda_available = check_cuda()
    
    print("\n[4] Checking Directories...")
    dirs_ok = check_directories()
    
    print("\n[5] Checking Required Files...")
    files_ok = check_files()
    
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    
    if python_ok and packages_ok and files_ok:
        print("✅ System is ready!")
        print("\nNext steps:")
        print("1. Run: python data_preparation.py (to download and prepare data)")
        print("2. Run: python train.py (to train models)")
        print("3. Run: python app.py (to start web server)")
    else:
        print("❌ Setup incomplete")
        if not python_ok:
            print("   - Upgrade Python to 3.8+")
        if not packages_ok:
            print("   - Install missing packages: pip install -r requirements.txt")
        if not files_ok:
            print("   - Ensure all project files are present")
    
    if not cuda_available:
        print("\n⚠️  Note: CUDA not available. Training will use CPU (slower)")
    
    print("=" * 60)

if __name__ == '__main__':
    main()
