"""
User Database Models for Uvular Disease Detection System
Stores user login credentials and tracking information
"""

from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
import re

db = SQLAlchemy()

class User(UserMixin, db.Model):
    """User model for managing registered users"""
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(150), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False, index=True)
    phone_number = db.Column(db.String(20), unique=True, nullable=False, index=True)
    password = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_login = db.Column(db.DateTime)
    predictions_count = db.Column(db.Integer, default=0)
    
    def __repr__(self):
        return f'<User {self.email}>'
    
    def set_password(self, password):
        """Hash and set password"""
        self.password = generate_password_hash(password)
    
    def check_password(self, password):
        """Verify password"""
        return check_password_hash(self.password, password)
    
    def update_last_login(self):
        """Update last login timestamp"""
        self.last_login = datetime.utcnow()
        db.session.commit()
    
    def increment_predictions(self):
        """Increment prediction count"""
        self.predictions_count += 1
        db.session.commit()
    
    def to_dict(self):
        """Convert user to dictionary"""
        return {
            'id': self.id,
            'name': self.name,
            'email': self.email,
            'phone_number': self.phone_number,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'last_login': self.last_login.isoformat() if self.last_login else None,
            'predictions_count': self.predictions_count
        }


def validate_email(email):
    """Validate email format"""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None


def validate_phone(phone):
    """Validate phone number format (basic validation)"""
    # Remove common separators
    clean_phone = re.sub(r'[\s\-().]', '', phone)
    # Check if it contains at least 10 digits
    digits = re.findall(r'\d', clean_phone)
    return len(digits) >= 10


def validate_password(password):
    """Validate password strength"""
    if len(password) < 6:
        return False, "Password must be at least 6 characters long"
    if not any(char.isupper() for char in password):
        return False, "Password must contain at least one uppercase letter"
    if not any(char.isdigit() for char in password):
        return False, "Password must contain at least one digit"
    return True, "Password is strong"


def user_exists(email=None, phone=None):
    """Check if user with given email or phone already exists"""
    if email:
        if User.query.filter_by(email=email.lower()).first():
            return True, "Email already registered"
    if phone:
        if User.query.filter_by(phone_number=phone).first():
            return True, "Phone number already registered"
    return False, ""


def create_user(name, email, phone_number, password):
    """Create a new user with validation"""
    errors = []
    
    # Validate inputs
    if not name or len(name.strip()) < 2:
        errors.append("Name must be at least 2 characters long")
    
    if not email or not validate_email(email):
        errors.append("Invalid email format")
    
    if not phone_number or not validate_phone(phone_number):
        errors.append("Invalid phone number format (minimum 10 digits required)")
    
    is_valid, msg = validate_password(password)
    if not is_valid:
        errors.append(msg)
    
    # Check for duplicates
    exists, msg = user_exists(email=email, phone=phone_number)
    if exists:
        errors.append(msg)
    
    if errors:
        return None, errors
    
    try:
        # Create new user
        user = User(
            name=name.strip(),
            email=email.lower(),
            phone_number=phone_number
        )
        user.set_password(password)
        
        db.session.add(user)
        db.session.commit()
        
        return user, ["User registered successfully"]
    except Exception as e:
        db.session.rollback()
        return None, [f"Database error: {str(e)}"]


def get_user_by_email(email):
    """Get user by email"""
    return User.query.filter_by(email=email.lower()).first()


def delete_user(user_id):
    """Delete a user by ID"""
    try:
        user = User.query.get(user_id)
        if user:
            db.session.delete(user)
            db.session.commit()
            return True, "User deleted successfully"
        return False, "User not found"
    except Exception as e:
        db.session.rollback()
        return False, f"Error deleting user: {str(e)}"
