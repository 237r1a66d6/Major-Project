import os
from flask import Flask, request, jsonify, render_template, send_from_directory, redirect, url_for, session, send_file
from flask_cors import CORS
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.utils import secure_filename
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import yaml
from pathlib import Path
import json
from datetime import datetime
import io
import base64
import textwrap
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from models import create_model
from gradcam_explainability import GradCAM, analyze_gradcam_regions
from risk_classification import RiskClassifier
from user_db import (
    db,
    User,
    create_user,
    get_user_by_email,
    validate_email,
    validate_phone,
    ensure_user_schema,
)

app = Flask(__name__)
CORS(app)

# Configuration
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Database Configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
# Rotate secret key to invalidate stale sessions and force fresh auth flow.
app.config['SECRET_KEY'] = os.environ.get('APP_SECRET_KEY', 'uvular-auth-v2-force-fresh-session-2026')
# Disable static file caching in development so frontend changes appear immediately.
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

# Initialize database
db.init_app(app)

# Initialize Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'register'  # Redirect to register (primary entry point)
login_manager.login_message = 'Please create an account to access this page.'

@login_manager.user_loader
def load_user(user_id):
    """Load user by ID for Flask-Login"""
    return User.query.get(int(user_id))

@login_manager.unauthorized_handler
def unauthorized():
    """Return JSON for API calls and redirect pages to register."""
    if request.path.startswith('/api/'):
        return jsonify({'error': 'Unauthorized'}), 401
    return redirect(url_for('register'))

UPLOAD_FOLDER = Path(config['server']['upload_folder'])
UPLOAD_FOLDER.mkdir(exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = None
model_architecture = 'resnet50'
gradcam = None
risk_classifier = None

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    """Preprocess image for model input"""
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)
    return image_tensor

def load_model():
    """Load the trained model and initialize explainability tools"""
    global model, gradcam, risk_classifier
    
    models_dir = Path(config['paths']['models'])
    model_path = models_dir / f"best_{model_architecture}.pth"
    
    if not model_path.exists():
        print(f"Model not found at {model_path}")
        print("Please train the model first using train.py")
        return False
    
    try:
        model = create_model(
            architecture=model_architecture,
            num_classes=config['model']['num_classes'],
            pretrained=False,
            dropout=config['model']['dropout']
        )
        
        checkpoint = torch.load(model_path, map_location=device)
        
        # Handle both checkpoint formats
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # Direct state_dict
            model.load_state_dict(checkpoint)
        
        model = model.to(device)
        model.eval()
        
        # Initialize Grad-CAM
        try:
            # Find target layer
            if hasattr(model, 'layer4'):
                target_layer = model.layer4[-1]
                if hasattr(target_layer, 'conv2'):
                    target_layer = target_layer.conv2
                elif hasattr(target_layer, 'conv3'):
                    target_layer = target_layer.conv3
            else:
                # Find last conv layer
                conv_layers = []
                for name, module in model.named_modules():
                    if isinstance(module, torch.nn.Conv2d):
                        conv_layers.append(module)
                target_layer = conv_layers[-1] if conv_layers else None
            
            if target_layer:
                gradcam = GradCAM(model, target_layer)
                print("✓ Grad-CAM initialized successfully")
            else:
                print("⚠ Warning: Could not initialize Grad-CAM")
                gradcam = None
        except Exception as e:
            print(f"⚠ Warning: Grad-CAM initialization failed: {e}")
            gradcam = None
        
        # Initialize risk classifier
        risk_classifier = RiskClassifier(model, device)
        print("✓ Risk classifier initialized successfully")
        
        print(f"✓ Model loaded successfully with comprehensive analysis")
        return True
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def predict_image(image_path):
    """Make prediction on image with comprehensive analysis"""
    if model is None:
        return None
    
    # Preprocess
    image_tensor = preprocess_image(image_path).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    # Prepare result
    class_names = ['Normal', 'Pharyngitis']
    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item()
    
    # Get probabilities for both classes
    probs = probabilities[0].cpu().numpy()
    
    # Enhanced prediction logic with clear decision boundaries
    # The model outputs: [normal_prob, pharyngitis_prob]
    normal_prob = float(probs[0])
    pharyngitis_prob = float(probs[1])
    
    # Apply intelligent thresholding for better classification
    PHARYNGITIS_MIN_THRESHOLD = 0.55  # Minimum confidence for pharyngitis prediction
    NORMAL_MIN_THRESHOLD = 0.50       # Minimum confidence for normal prediction
    
    print(f"\n🔍 Prediction Analysis:")
    print(f"   Normal probability: {normal_prob:.4f}")
    print(f"   Pharyngitis probability: {pharyngitis_prob:.4f}")
    print(f"   Initial prediction: {predicted_class} ({confidence_score:.4f})")
    
    # Refined classification logic
    if pharyngitis_prob >= PHARYNGITIS_MIN_THRESHOLD:
        # High confidence pharyngitis detection
        predicted_class = 'Pharyngitis'
        predicted = torch.tensor([1])
        confidence_score = pharyngitis_prob
        print(f"   ✓ Confirmed as Pharyngitis (probability: {pharyngitis_prob:.4f})")
    elif normal_prob >= NORMAL_MIN_THRESHOLD:
        # Clear normal classification
        predicted_class = 'Normal'
        predicted = torch.tensor([0])
        confidence_score = normal_prob
        print(f"   ✓ Confirmed as Normal (probability: {normal_prob:.4f})")
    else:
        # Uncertain case - use higher probability with caution
        if pharyngitis_prob > normal_prob:
            predicted_class = 'Pharyngitis (Low Confidence)'
            predicted = torch.tensor([1])
            confidence_score = pharyngitis_prob
            print(f"   ⚠ Uncertain - leaning towards Pharyngitis ({pharyngitis_prob:.4f})")
        else:
            predicted_class = 'Normal (Low Confidence)'
            predicted = torch.tensor([0])
            confidence_score = normal_prob
            print(f"   ⚠ Uncertain - leaning towards Normal ({normal_prob:.4f})")
    
    # Get detailed risk assessment
    risk_assessment = None
    if risk_classifier:
        risk_assessment = risk_classifier.classify_risk(probs, predicted.item())
    else:
        # Fallback to simple risk level
        risk_assessment = {
            'risk_level': get_risk_level(confidence_score, predicted.item()),
            'risk_score': 0,
            'danger_probability': float(probs[1]),
            'clinical_recommendation': 'Consult a medical professional for proper diagnosis.'
        }
    
    # Generate Grad-CAM if available
    gradcam_data = None
    region_analysis = None
    if gradcam:
        try:
            cam, _, _ = gradcam.generate_cam(image_tensor, predicted.item())
            region_analysis = analyze_gradcam_regions(cam)
            
            # Create overlay
            original_image = Image.open(str(image_path)).convert('RGB')
            original_resized = original_image.resize((224, 224))
            overlayed, heatmap = gradcam.overlay_heatmap(original_resized, cam, alpha=0.4)
            
            # Convert to base64
            overlay_buffer = io.BytesIO()
            Image.fromarray(overlayed).save(overlay_buffer, format='PNG')
            gradcam_data = base64.b64encode(overlay_buffer.getvalue()).decode('utf-8')
        except Exception as e:
            print(f"Grad-CAM generation failed: {e}")
    
    result = {
        'prediction': predicted_class,
        'confidence': float(confidence_score),
        'probabilities': {
            'Normal': float(probs[0]),
            'Pharyngitis': float(probs[1])
        },
        'risk_assessment': risk_assessment,
        'gradcam_data': gradcam_data,
        'region_analysis': region_analysis
    }
    
    return result

def get_risk_level(confidence, predicted_class):
    """Determine risk level based on prediction"""
    if predicted_class == 0:  # Normal
        if confidence >= 0.9:
            return 'Very Low Risk - Healthy'
        elif confidence >= 0.7:
            return 'Low Risk - Normal'
        else:
            return 'Low Risk - Likely Normal'
    else:  # Pharyngitis
        if confidence >= 0.9:
            return 'High Risk - Strong Pharyngitis Indication'
        elif confidence >= 0.75:
            return 'Moderate-High Risk - Likely Pharyngitis'
        elif confidence >= 0.6:
            return 'Moderate Risk - Possible Pharyngitis'
        else:
            return 'Low-Moderate Risk - Uncertain'

def save_prediction_history(filename, result):
    """Save prediction to history file"""
    history_file = Path('prediction_history.json')
    
    # Load existing history
    if history_file.exists():
        with open(history_file, 'r') as f:
            history = json.load(f)
    else:
        history = []
    
    # Prepare history entry
    history_entry = {
        'timestamp': datetime.now().isoformat(),
        'filename': filename,
        'prediction': result['prediction'],
        'confidence': result['confidence'],
        'risk_level': result.get('risk_assessment', {}).get('risk_level', 'Unknown'),
        'probabilities': result['probabilities']
    }
    
    history.append(history_entry)
    
    # Save history
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)


def _draw_wrapped_text(pdf, text, x, y, max_chars=95, line_height=16):
    """Draw wrapped text and return updated y position."""
    if text is None:
        return y
    lines = textwrap.wrap(str(text), width=max_chars) or [""]
    for line in lines:
        pdf.drawString(x, y, line)
        y -= line_height
    return y


def _build_ai_explanation(result):
    """Build a clinician-friendly explanation of how AI reached the decision."""
    probs = result.get('probabilities', {})
    normal_prob = float(probs.get('Normal', 0.0))
    phar_prob = float(probs.get('Pharyngitis', 0.0))
    confidence = float(result.get('confidence', 0.0))
    prediction = result.get('prediction', 'Unknown')

    explanation = []
    explanation.append(
        f"The model predicted '{prediction}' with confidence {confidence * 100:.2f}%."
    )
    explanation.append(
        f"Class probabilities: Normal {normal_prob * 100:.2f}%, Pharyngitis {phar_prob * 100:.2f}%."
    )

    margin = abs(normal_prob - phar_prob)
    explanation.append(
        f"Decision margin between classes is {margin * 100:.2f}%, which indicates "
        + ("a clear separation." if margin >= 0.2 else "a close/uncertain case.")
    )

    risk = result.get('risk_assessment', {}) or {}
    if risk:
        risk_level = risk.get('risk_level', 'Unknown')
        risk_score = risk.get('risk_score', 'N/A')
        danger_prob = risk.get('danger_probability', 0)
        explanation.append(
            f"Risk analysis: level '{risk_level}', score {risk_score}, danger probability {float(danger_prob) * 100:.2f}%."
        )

    region = result.get('region_analysis', {}) or {}
    if region:
        coverage = region.get('coverage_percentage')
        attn = region.get('attention_pattern', {}) or {}
        cx = attn.get('center_x')
        cy = attn.get('center_y')
        if coverage is not None:
            explanation.append(
                f"Grad-CAM attention coverage is {float(coverage):.2f}% of the image, highlighting diagnostically relevant regions."
            )
        if cx is not None and cy is not None:
            explanation.append(
                f"Main attention hotspot is centered around ({float(cx):.1f}%, {float(cy):.1f}%) in the image."
            )

    return explanation

def generate_visualization(image_path, prediction_result):
    """Generate visualization with prediction overlay"""
    try:
        image = Image.open(str(image_path)).convert('RGB')
        image = image.resize((400, 400), Image.BILINEAR)
        
        prediction = prediction_result['prediction']
        confidence = prediction_result['confidence']
        
        # Choose color based on class
        color = (16, 185, 129) if prediction == 'Normal' else (239, 68, 68)
        
        # Draw overlay with better visibility
        draw = ImageDraw.Draw(image)
        
        # Draw border
        draw.rectangle([(5, 5), (395, 395)], outline=color, width=5)
        
        # Draw text background for better visibility
        draw.rectangle([(10, 10), (390, 70)], fill=(255, 255, 255, 200))
        
        # Try to use a default font, fallback to basic if not available
        try:
            font_large = ImageFont.truetype("arial.ttf", 20)
            font_small = ImageFont.truetype("arial.ttf", 16)
        except:
            font_large = ImageFont.load_default()
            font_small = ImageFont.load_default()
        
        # Draw text
        draw.text((15, 15), prediction, fill=color, font=font_large)
        draw.text((15, 45), f"Confidence: {confidence:.1%}", fill=color, font=font_small)
        
        # Convert to base64 for web display
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        return img_base64
    except Exception as e:
        print(f"Error in generate_visualization: {e}")
        # Return a simple encoded image if visualization fails
        image = Image.open(str(image_path)).convert('RGB')
        image = image.resize((400, 400), Image.BILINEAR)
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

# ===================== LOGIN ROUTES =====================

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Handle user login"""
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        data = request.get_json()
        email = data.get('email', '').strip().lower()
        password = data.get('password', '')
        
        # Validate input
        if not email or not password:
            return jsonify({'success': False, 'message': 'Email and password required'}), 400

        # Find user by email.
        user = get_user_by_email(email)

        if user is None:
            return jsonify({'success': False, 'message': 'Invalid email or password'}), 401
        
        # Check password
        if not user.check_password(password):
            return jsonify({'success': False, 'message': 'Invalid email or password'}), 401
        
        # Login user (session-only; user must re-enter details next browser session)
        login_user(user, remember=False)
        session['details_collected'] = True
        user.update_last_login()
        
        return jsonify({
            'success': True,
            'message': 'Login successful',
            'redirect': url_for('index')
        })
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    """Handle user registration"""
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        data = request.get_json()
        name = data.get('name', '').strip()
        email = data.get('email', '').strip()
        phone_number = data.get('phone_number', '').strip()
        password = data.get('password', '')
        confirm_password = data.get('confirm_password', '')
        
        # Validate passwords match
        if password != confirm_password:
            return jsonify({'success': False, 'message': 'Passwords do not match'}), 400
        
        # Create user
        user, messages = create_user(name, email, phone_number, password)
        
        if user is None:
            return jsonify({'success': False, 'message': '; '.join(messages)}), 400
        
        # Auto-login after registration (session-only)
        login_user(user, remember=False)
        session['details_collected'] = True
        
        return jsonify({
            'success': True,
            'message': 'Registration successful',
            'redirect': url_for('index')
        })
    
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    """Handle user logout"""
    logout_user()
    session.pop('details_collected', None)
    return redirect(url_for('register'))

@app.route('/api/current-user')
@login_required
def get_current_user():
    """Get current logged-in user info"""
    return jsonify(current_user.to_dict())

@app.route('/api/auth-status')
def auth_status():
    """Get authentication status for frontend guards."""
    if current_user.is_authenticated:
        return jsonify({'authenticated': True, 'user': current_user.to_dict()})
    return jsonify({'authenticated': False})

@app.route('/api/check-duplicate', methods=['POST'])
def check_duplicate():
    """Check if email or phone already exists."""
    data = request.get_json()
    email = data.get('email', '').strip().lower()
    phone = data.get('phone_number', '').strip()
    
    result = {
        'email_exists': False,
        'phone_exists': False,
        'email_valid': True,
        'phone_valid': True
    }
    
    if email:
        result['email_valid'] = validate_email(email)
        if result['email_valid']:
            result['email_exists'] = User.query.filter_by(email=email).first() is not None
    
    if phone:
        result['phone_valid'] = validate_phone(phone)
        if result['phone_valid']:
            result['phone_exists'] = User.query.filter_by(phone_number=phone).first() is not None
    
    return jsonify(result)

@app.route('/')
def index():
    """Serve main page"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
@login_required
def predict():
    """API endpoint for prediction"""
    if model is None:
        print("ERROR: Model not loaded")
        return jsonify({'error': 'Model not loaded'}), 500
    
    # Check if file is present
    if 'file' not in request.files:
        print("ERROR: No file in request")
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        print("ERROR: Empty filename")
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        print(f"ERROR: Invalid file type: {file.filename}")
        return jsonify({'error': 'Invalid file type'}), 400
    
    try:
        # Save file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{filename}"
        filepath = app.config['UPLOAD_FOLDER'] / filename
        file.save(filepath)
        print(f"File saved: {filepath}")
        
        # Make prediction
        print("Making prediction...")
        result = predict_image(filepath)
        
        if result is None:
            print("ERROR: Prediction returned None")
            return jsonify({'error': 'Prediction failed'}), 500
        
        print(f"Prediction result: {result['prediction']} ({result['confidence']:.2f})")
        
        # Generate visualization
        print("Generating visualization...")
        viz_base64 = generate_visualization(filepath, result)
        
        # Add visualization to result
        result['visualization'] = viz_base64
        result['filename'] = filename
        result['timestamp'] = timestamp
        
        # Save prediction history
        save_prediction_history(filename, result)
        
        # Increment user's prediction count
        if current_user:
            current_user.increment_predictions()
        
        print("Success! Returning result")
        return jsonify(result)
    
    except Exception as e:
        print(f"ERROR in predict endpoint: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/history', methods=['GET'])
@login_required
def get_history():
    """Get prediction history"""
    history_file = Path('prediction_history.json')
    
    if not history_file.exists():
        return jsonify([])
    
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    # Return last 50 predictions
    return jsonify(history[-50:])

@app.route('/api/stats', methods=['GET'])
@login_required
def get_stats():
    """Get prediction statistics"""
    history_file = Path('prediction_history.json')
    
    if not history_file.exists():
        return jsonify({
            'total_predictions': 0,
            'normal_count': 0,
            'pharyngitis_count': 0,
            'average_confidence': 0
        })
    
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    if len(history) == 0:
        return jsonify({
            'total_predictions': 0,
            'normal_count': 0,
            'pharyngitis_count': 0,
            'average_confidence': 0
        })
    
    normal_count = sum(1 for h in history if h['prediction'] == 'Normal')
    pharyngitis_count = sum(1 for h in history if h['prediction'] == 'Pharyngitis')
    
    stats = {
        'total_predictions': len(history),
        'normal_count': normal_count,
        'pharyngitis_count': pharyngitis_count,
        'average_confidence': np.mean([h['confidence'] for h in history])
    }
    
    return jsonify(stats)

@app.route('/api/model-info', methods=['GET'])
@login_required
def get_model_info():
    """Get model information"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    info = {
        'architecture': model_architecture,
        'device': str(device),
        'num_classes': config['model']['num_classes'],
        'input_size': config['image']['size']
    }
    
    return jsonify(info)

@app.route('/uploads/<filename>')
@login_required
def uploaded_file(filename):
    """Serve uploaded files"""
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route('/api/analyze-dataset', methods=['GET'])
@login_required
def analyze_dataset():
    """Run dataset analysis"""
    try:
        from dataset_analysis import DatasetAnalyzer
        analyzer = DatasetAnalyzer()
        
        # Run analyses (capture output)
        import sys
        from io import StringIO
        
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        
        structure = analyzer.analyze_dataset_structure()
        properties = analyzer.analyze_image_properties()
        class_chars = analyzer.analyze_class_characteristics()
        weaknesses = analyzer.identify_dataset_weaknesses()
        
        sys.stdout = old_stdout
        
        return jsonify({
            'structure': analyzer.results.get('structure'),
            'properties': analyzer.results.get('properties'),
            'class_characteristics': analyzer.results.get('class_characteristics'),
            'weaknesses': weaknesses
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

        history = json.load(f)
    
    normal_count = sum(1 for h in history if h['prediction'] == 'Normal')
    pharyngitis_count = len(history) - normal_count
    
    stats = {
        'total_predictions': len(history),
        'normal_count': normal_count,
        'pharyngitis_count': pharyngitis_count,
        'average_confidence': np.mean([h['confidence'] for h in history])
    }
    
    return jsonify(stats)


@app.route('/api/report/pdf', methods=['POST'])
@login_required
def generate_pdf_report():
    """Generate a formatted PDF report with patient and AI explanation details."""
    data = request.get_json() or {}
    result = data.get('result') or {}

    if not result:
        return jsonify({'error': 'No result payload provided'}), 400

    now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    filename = data.get('filename') or f"diagnosis_report_{int(datetime.now().timestamp())}.pdf"
    if not filename.lower().endswith('.pdf'):
        filename = f"{filename}.pdf"

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    y = height - 50
    pdf.setFont('Helvetica-Bold', 18)
    pdf.drawString(40, y, 'Uvular Disease Detection - Diagnostic Report')

    y -= 28
    pdf.setFont('Helvetica', 11)
    pdf.drawString(40, y, f"Generated at: {now_str}")

    y -= 18
    pdf.drawString(40, y, f"Patient/User Name: {current_user.name}")

    y -= 16
    pdf.drawString(40, y, f"Registered Email: {current_user.email}")

    y -= 16
    pdf.drawString(40, y, f"Phone Number: {current_user.phone_number}")

    y -= 24
    pdf.setFont('Helvetica-Bold', 13)
    pdf.drawString(40, y, 'Prediction Summary')

    y -= 18
    pdf.setFont('Helvetica', 11)
    prediction = result.get('prediction', 'Unknown')
    confidence = float(result.get('confidence', 0.0))
    probs = result.get('probabilities', {})
    pdf.drawString(40, y, f"Diagnosis: {prediction}")

    y -= 16
    pdf.drawString(40, y, f"Confidence: {confidence * 100:.2f}%")

    y -= 16
    pdf.drawString(
        40,
        y,
        f"Probabilities -> Normal: {float(probs.get('Normal', 0.0)) * 100:.2f}% | "
        f"Pharyngitis: {float(probs.get('Pharyngitis', 0.0)) * 100:.2f}%",
    )

    risk = result.get('risk_assessment', {}) or {}
    if risk:
        y -= 16
        pdf.drawString(40, y, f"Risk Level: {risk.get('risk_level', 'Unknown')}")

        y -= 16
        pdf.drawString(40, y, f"Risk Score: {risk.get('risk_score', 'N/A')}")

    y -= 24
    pdf.setFont('Helvetica-Bold', 13)
    pdf.drawString(40, y, 'How the AI identified this case')

    y -= 18
    pdf.setFont('Helvetica', 11)
    explanations = _build_ai_explanation(result)
    for idx, item in enumerate(explanations, start=1):
        if y < 90:
            pdf.showPage()
            y = height - 50
            pdf.setFont('Helvetica', 11)
        y = _draw_wrapped_text(pdf, f"{idx}. {item}", 50, y, max_chars=95, line_height=15)
        y -= 2

    recommendation = (risk or {}).get('clinical_recommendation')
    if recommendation:
        y -= 10
        if y < 90:
            pdf.showPage()
            y = height - 50
        pdf.setFont('Helvetica-Bold', 12)
        pdf.drawString(40, y, 'Clinical Recommendation')
        y -= 16
        pdf.setFont('Helvetica', 11)
        y = _draw_wrapped_text(pdf, recommendation, 50, y, max_chars=95, line_height=15)

    y -= 20
    if y < 70:
        pdf.showPage()
        y = height - 50
    pdf.setFont('Helvetica-Oblique', 9)
    pdf.drawString(
        40,
        y,
        'Disclaimer: This AI result is a decision-support output and not a substitute for professional medical diagnosis.',
    )

    pdf.save()
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name=filename, mimetype='application/pdf')

if __name__ == '__main__':
    print("Starting Comprehensive Uvular Disease Detection Server...")
    print(f"Device: {device}")
    
    # Initialize database
    with app.app_context():
        db.create_all()
        ensure_user_schema()
        print("✓ Database initialized")
    
    # Load model
    if load_model():
        print("\n" + "="*60)
        print("🚀 SERVER IS READY!")
        print("="*60)
        print(f"Access: http://{config['server']['host']}:{config['server']['port']}")
        print("\nFeatures Enabled:")
        print("  ✓ Deep Learning Prediction (ResNet50)")
        print("  ✓ Grad-CAM Explainability")
        print("  ✓ Multi-Level Risk Assessment")
        print("  ✓ Dataset Analysis API")
        print("  ✓ User Login & Registration")
        print("="*60 + "\n")
        
        app.run(
            host=config['server']['host'],
            port=config['server']['port'],
            debug=config['server']['debug']
        )
    else:
        print("\n❌ Failed to load model. Please train the model first.")
        print("Run: python retrain_quick.py")

