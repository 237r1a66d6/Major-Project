"""
One-command setup: Download data and train model
"""
import subprocess
import sys
from pathlib import Path

def run_command(cmd, description):
    """Run a command and show progress"""
    print(f"\n{'='*60}")
    print(description)
    print(f"{'='*60}\n")
    
    result = subprocess.run(cmd, shell=True)
    return result.returncode == 0

def main():
    print("""
    ╔════════════════════════════════════════════════════════════╗
    ║   Pharyngitis Detection - Automated Setup & Training      ║
    ╚════════════════════════════════════════════════════════════╝
    """)
    
    # Step 1: Download dataset
    print("\n[Step 1/2] Downloading Dataset...")
    python_exe = sys.executable
    
    if not run_command(f'"{python_exe}" download_dataset.py', 
                       "Downloading pharyngitis dataset from Kaggle"):
        print("\n❌ Dataset download failed!")
        print("\nManual steps:")
        print("1. Download from: https://www.kaggle.com/datasets/bebeaa/pharyngitis-images-dataset")
        print("2. Extract to 'data/raw' folder")
        print("3. Then run: python quick_train.py")
        
        response = input("\nContinue with training anyway? (y/n): ")
        if response.lower() != 'y':
            return
    
    # Step 2: Train model
    print("\n[Step 2/2] Training Model...")
    if not run_command(f'"{python_exe}" quick_train.py', 
                       "Training the model on your dataset"):
        print("\n❌ Training failed!")
        print("Please check the error messages above")
        return
    
    print("""
    
    ╔════════════════════════════════════════════════════════════╗
    ║              🎉 Setup Complete! 🎉                         ║
    ╚════════════════════════════════════════════════════════════╝
    
    Your model is now trained and ready to use!
    
    To start the web application:
        python app.py
    
    Then open your browser to:
        http://127.0.0.1:5000
    
    Upload any pharyngeal image to test the model!
    """)

if __name__ == '__main__':
    main()
