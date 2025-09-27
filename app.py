#!/usr/bin/env python3
"""
AI vs Real Face Detection - Flask Web Application
================================================

A complete web application that allows users to upload face images
and get predictions on whether they are real or AI-generated.

Features:
- File upload interface
- Image preprocessing and model prediction
- Real-time results with confidence scores
- Clean, responsive web interface

Requirements:
- Flask
- TensorFlow/Keras
- Pillow (PIL)
- Werkzeug

Author: Kiro AI Assistant
"""

import os
import numpy as np
from flask import Flask, request, render_template, redirect, url_for, flash, jsonify, session
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import tensorflow as tf
from tensorflow import keras
from PIL import Image
from pymongo import MongoClient
from bson.objectid import ObjectId
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configure TensorFlow GPU memory growth to prevent CUDA errors
try:
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ Configured {len(gpus)} GPU(s) for memory growth")
except Exception as e:
    print(f"⚠️ GPU configuration warning: {str(e)}")

# Set TensorFlow to use CPU if GPU memory issues persist
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Use first GPU, set to '' for CPU only

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'genreai-secret-key-change-in-production-2024'  # Change this in production!

# Configuration
class Config:
    """Application configuration"""
    
    # Model settings
    MODEL_PATH = 'best_ai_face_detector.h5'
    IMG_SIZE = 224  # Model input size (change to 299 for XceptionNet)
    CLASS_NAMES = ['ai', 'real']  # Must match training order - CHECK: ai=0, real=1
    
    # Upload settings
    UPLOAD_FOLDER = 'static/uploads'
    MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB max file size
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff', 'webp'}
    
    # Create upload directory if it doesn't exist
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

config = Config()
app.config['UPLOAD_FOLDER'] = config.UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = config.MAX_FILE_SIZE

# Ensure upload directory exists
os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)
print(f"📁 Upload folder: {config.UPLOAD_FOLDER}")
print(f"📊 Upload folder exists: {os.path.exists(config.UPLOAD_FOLDER)}")

# Global model variable (loaded once at startup)
model = None

# MongoDB Atlas Configuration
MONGODB_URI = "mongodb+srv://tusharkukwase24_db_user:f6ZbbctHbhutmOW2@genreai.o75eidq.mongodb.net/genreai_db?retryWrites=true&w=majority"
DATABASE_NAME = "genreai_db"

# Global MongoDB client
mongo_client = None
db = None
use_local_storage = False

# Database initialization
def init_db():
    """Initialize MongoDB Atlas connection with fallback to local storage"""
    
    global mongo_client, db, use_local_storage
    
    try:
        # Try MongoDB Atlas connection with proper SSL configuration
        mongo_client = MongoClient(
            MONGODB_URI,
            serverSelectionTimeoutMS=10000,  # 10 second timeout
            connectTimeoutMS=10000,
            socketTimeoutMS=10000,
            maxPoolSize=50,
            retryWrites=True,
            tls=True,  # Use tls instead of ssl
            tlsAllowInvalidCertificates=True  # Allow invalid certificates for Atlas
        )
        
        db = mongo_client[DATABASE_NAME]
        
        # Test the connection with a simple operation
        db.test_collection.insert_one({"test": "connection"})
        db.test_collection.delete_one({"test": "connection"})
        print("✅ MongoDB Atlas connected successfully!")
        
        # Create indexes for better performance
        try:
            db.users.create_index("email", unique=True)
            db.analysis_history.create_index("user_id")
            print("✅ Database indexes created successfully")
        except Exception as idx_error:
            print(f"⚠️ Index creation warning: {str(idx_error)}")
        
        use_local_storage = False
        return True
        
    except Exception as e:
        print(f"❌ MongoDB Atlas connection failed: {str(e)}")
        print("🔄 Falling back to local SQLite database...")
        
        # Fallback to local SQLite database
        try:
            import sqlite3
            
            # Create local SQLite database
            conn = sqlite3.connect('genreai_local.db')
            cursor = conn.cursor()
            
            # Create users table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    mobile TEXT,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_login TIMESTAMP
                )
            ''')
            
            # Create analysis history table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS analysis_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    image_filename TEXT NOT NULL,
                    prediction_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    ai_probability REAL NOT NULL,
                    real_probability REAL NOT NULL,
                    message TEXT NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            conn.commit()
            conn.close()
            
            use_local_storage = True
            print("✅ Local SQLite database initialized successfully!")
            return True
            
        except Exception as sqlite_error:
            print(f"❌ SQLite fallback also failed: {str(sqlite_error)}")
            use_local_storage = False
            return False

# Authentication helper functions
def create_user(name, email, mobile, password):
    """Create a new user account in MongoDB or SQLite"""
    
    try:
        if use_local_storage:
            # Use SQLite database
            import sqlite3
            conn = sqlite3.connect('genreai_local.db')
            cursor = conn.cursor()
            
            # Check if user already exists
            cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
            existing_user = cursor.fetchone()
            if existing_user:
                conn.close()
                return False, "User with this email already exists"
            
            # Hash password and create user
            password_hash = generate_password_hash(password)
            cursor.execute("""
                INSERT INTO users (name, email, mobile, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (name, email, mobile, password_hash, datetime.now().isoformat()))
            
            user_id = str(cursor.lastrowid)
            conn.commit()
            conn.close()
            
            print(f"✅ User created successfully in SQLite: {email}")
            return True, user_id
            
        else:
            # Use MongoDB
            if db is None:
                return False, "Database connection not available"
                
            # Check if user already exists
            existing_user = db.users.find_one({"email": email})
            if existing_user:
                return False, "User with this email already exists"
            
            # Hash password and create user document
            password_hash = generate_password_hash(password)
            user_doc = {
                "name": name,
                "email": email,
                "mobile": mobile,
                "password_hash": password_hash,
                "created_at": datetime.now(),
                "last_login": None,
                "is_active": True,
                "profile": {
                    "avatar": None,
                    "bio": "",
                    "preferences": {
                        "theme": "dark",
                        "notifications": True
                    }
                }
            }
            
            # Insert user into MongoDB
            result = db.users.insert_one(user_doc)
            user_id = str(result.inserted_id)
            
            print(f"✅ User created successfully in MongoDB: {email}")
            return True, user_id
        
    except Exception as e:
        print(f"❌ Error creating user: {str(e)}")
        return False, str(e)

def authenticate_user(email, password):
    """Authenticate user login with MongoDB or SQLite"""
    
    try:
        if use_local_storage:
            # Use SQLite database
            import sqlite3
            conn = sqlite3.connect('genreai_local.db')
            cursor = conn.cursor()
            
            # Find user by email
            cursor.execute("SELECT id, name, email, mobile, password_hash, created_at FROM users WHERE email = ?", (email,))
            user = cursor.fetchone()
            
            if user and check_password_hash(user[4], password):  # user[4] is password_hash
                # Update last login
                cursor.execute("UPDATE users SET last_login = ? WHERE id = ?", 
                             (datetime.now().isoformat(), user[0]))
                conn.commit()
                
                user_data = {
                    'id': str(user[0]),
                    'name': user[1],
                    'email': user[2],
                    'mobile': user[3] or "",
                    'created_at': user[5]
                }
                
                conn.close()
                print(f"✅ User authenticated successfully in SQLite: {email}")
                return True, user_data
            
            conn.close()
            return False, "Invalid email or password"
            
        else:
            # Use MongoDB
            if db is None:
                return False, "Database connection not available"
                
            # Find user by email
            user = db.users.find_one({"email": email, "is_active": True})
            
            if user and check_password_hash(user["password_hash"], password):
                # Update last login
                db.users.update_one(
                    {"_id": user["_id"]},
                    {"$set": {"last_login": datetime.now()}}
                )
                
                user_data = {
                    'id': str(user["_id"]),
                    'name': user["name"],
                    'email': user["email"],
                    'mobile': user.get("mobile", ""),
                    'created_at': user["created_at"]
                }
                
                print(f"✅ User authenticated successfully in MongoDB: {email}")
                return True, user_data
            
            return False, "Invalid email or password"
        
    except Exception as e:
        print(f"❌ Error authenticating user: {str(e)}")
        return False, str(e)

def save_analysis_to_history(user_id, image_filename, prediction_result):
    """Save analysis result to user's history in MongoDB or SQLite"""
    
    try:
        # Get image path from prediction result
        image_path = prediction_result.get('image_path', f'uploads/{image_filename}')
        
        if use_local_storage:
            # Use SQLite database - add image_path column
            import sqlite3
            conn = sqlite3.connect('genreai_local.db')
            cursor = conn.cursor()
            
            # First, check if image_path column exists, if not add it
            cursor.execute("PRAGMA table_info(analysis_history)")
            columns = [column[1] for column in cursor.fetchall()]
            if 'image_path' not in columns:
                cursor.execute("ALTER TABLE analysis_history ADD COLUMN image_path TEXT")
                print("✅ Added image_path column to analysis_history table")
            
            cursor.execute("""
                INSERT INTO analysis_history 
                (user_id, image_filename, image_path, prediction_class, confidence, ai_probability, real_probability, message, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                user_id,
                image_filename,
                image_path,
                prediction_result["class"],
                prediction_result["confidence"],
                prediction_result["probabilities"]["ai"],
                prediction_result["probabilities"]["real"],
                prediction_result["message"],
                datetime.now().isoformat()
            ))
            
            conn.commit()
            conn.close()
            print(f"✅ Analysis saved to SQLite history for user: {user_id}")
            
        else:
            # Use MongoDB
            if db is None:
                print("❌ Database connection not available for saving history")
                return
                
            analysis_doc = {
                "user_id": user_id,
                "image_filename": image_filename,
                "image_path": image_path,
                "prediction": {
                    "class": prediction_result["class"],
                    "confidence": prediction_result["confidence"],
                    "probabilities": prediction_result["probabilities"],
                    "message": prediction_result["message"]
                },
                "timestamp": datetime.now(),
                "model_version": "v1.0"
            }
            
            db.analysis_history.insert_one(analysis_doc)
            print(f"✅ Analysis saved to MongoDB history for user: {user_id}")
        
    except Exception as e:
        print(f"❌ Error saving analysis to history: {str(e)}")

def get_user_analysis_history(user_id, limit=50):
    """Get user's analysis history from MongoDB or SQLite"""
    
    try:
        if use_local_storage:
            # Use SQLite database
            import sqlite3
            conn = sqlite3.connect('genreai_local.db')
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT id, image_filename, image_path, prediction_class, confidence, 
                       ai_probability, real_probability, message, timestamp
                FROM analysis_history 
                WHERE user_id = ? 
                ORDER BY timestamp DESC 
                LIMIT ?
            """, (user_id, limit))
            
            rows = cursor.fetchall()
            conn.close()
            
            # Convert SQLite rows to MongoDB-like format
            history = []
            for row in rows:
                # Handle both old records (without image_path) and new records (with image_path)
                if len(row) >= 9 and row[2]:  # New format with image_path
                    image_path = row[2]
                    prediction_class = row[3]
                    confidence = row[4]
                    ai_prob = row[5]
                    real_prob = row[6]
                    message = row[7]
                    timestamp = row[8]
                else:  # Old format without image_path
                    image_path = f'uploads/{row[1]}'
                    prediction_class = row[2] if len(row) > 2 else 'unknown'
                    confidence = row[3] if len(row) > 3 else 0
                    ai_prob = row[4] if len(row) > 4 else 0
                    real_prob = row[5] if len(row) > 5 else 0
                    message = row[6] if len(row) > 6 else 'No message'
                    timestamp = row[7] if len(row) > 7 else datetime.now().isoformat()
                
                history.append({
                    '_id': row[0],
                    'image_filename': row[1],
                    'image_path': image_path,
                    'prediction': {
                        'class': prediction_class,
                        'confidence': confidence,
                        'probabilities': {
                            'ai': ai_prob,
                            'real': real_prob
                        },
                        'message': message
                    },
                    'timestamp': datetime.fromisoformat(timestamp) if isinstance(timestamp, str) else timestamp
                })
            
            return history
            
        else:
            # Use MongoDB
            if db is None:
                print("❌ Database connection not available for getting history")
                return []
                
            history = list(db.analysis_history.find(
                {"user_id": user_id}
            ).sort("timestamp", -1).limit(limit))
            
            return history
        
    except Exception as e:
        print(f"❌ Error getting analysis history: {str(e)}")
        return []

def login_required(f):
    """Decorator to require login for protected routes"""
    
    from functools import wraps
    
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'error')
            return redirect(url_for('auth_page'))
        return f(*args, **kwargs)
    return decorated_function

# Initialize database on startup
init_db()

def load_model():
    """
    Load the trained deep learning model
    
    Returns:
        model: Loaded Keras model or None if failed
    """
    global model
    
    if model is not None:
        return model
    
    try:
        # Check if model file exists
        if not os.path.exists(config.MODEL_PATH):
            print(f"❌ Model file not found: {config.MODEL_PATH}")
            print(f"📁 Current directory: {os.getcwd()}")
            print(f"📂 Files in directory: {os.listdir('.')}")
            return None
        
        # Check file size
        file_size = os.path.getsize(config.MODEL_PATH)
        print(f"🔄 Loading model from: {config.MODEL_PATH}")
        print(f"📊 File size: {file_size:,} bytes ({file_size / (1024*1024):.1f} MB)")
        
        # Check TensorFlow version
        print(f"📋 TensorFlow version: {tf.__version__}")
        
        # Check if file is readable
        try:
            with open(config.MODEL_PATH, 'rb') as f:
                f.read(100)  # Try to read first 100 bytes
            print("✅ Model file is readable")
        except Exception as e:
            print(f"❌ Cannot read model file: {e}")
            return None
        
        # Load model with error handling
        print("🔄 Loading Keras model...")
        model = keras.models.load_model(config.MODEL_PATH)
        print("✅ Model loaded successfully!")
        print(f"📊 Model input shape: {model.input_shape}")
        print(f"📊 Model output shape: {model.output_shape}")
        print(f"📊 Total parameters: {model.count_params():,}")
        
        # Test model with dummy input
        print("🧪 Testing model with dummy input...")
        dummy_input = np.random.random((1, config.IMG_SIZE, config.IMG_SIZE, 3)).astype(np.float32)
        dummy_output = model.predict(dummy_input, verbose=0)
        print(f"✅ Model test successful! Output shape: {dummy_output.shape}")
        
        return model
        
    except ImportError as e:
        print(f"❌ Import error: {str(e)}")
        print("💡 Please install required packages: pip install -r requirements.txt")
        return None
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        print(f"❌ Error type: {type(e).__name__}")
        
        # Provide specific error solutions
        error_msg = str(e).lower()
        if "no module named" in error_msg:
            print("💡 Missing dependency. Install with: pip install -r requirements.txt")
        elif "tensorflow" in error_msg:
            print("💡 TensorFlow issue. Try: pip install --upgrade tensorflow")
        elif "hdf5" in error_msg or "h5py" in error_msg:
            print("💡 HDF5 issue. Try: pip install --upgrade h5py")
        elif "version" in error_msg:
            print("💡 Version compatibility issue. Model may have been saved with different TF version")
        else:
            print("💡 Check if model file is corrupted or incompatible")
        
        import traceback
        traceback.print_exc()
        return None

def allowed_file(filename):
    """
    Check if uploaded file has allowed extension
    
    Args:
        filename (str): Name of the uploaded file
    
    Returns:
        bool: True if file extension is allowed
    """
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in config.ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    """
    Preprocess image for model prediction
    
    Args:
        image_path (str): Path to the uploaded image
    
    Returns:
        np.array: Preprocessed image array or None if error
    """
    try:
        print(f"📂 Loading image from: {image_path}")
        
        # Check if file exists
        if not os.path.exists(image_path):
            print(f"❌ Image file not found: {image_path}")
            return None
        
        # Load image using PIL
        img = Image.open(image_path)
        print(f"📊 Original image - Mode: {img.mode}, Size: {img.size}")
        
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
            print("🔄 Converted image to RGB")
        
        # Resize to model input size
        original_size = img.size
        img = img.resize((config.IMG_SIZE, config.IMG_SIZE), Image.Resampling.LANCZOS)
        print(f"🔄 Resized image from {original_size} to {img.size}")
        
        # Convert to numpy array and normalize
        img_array = np.array(img, dtype=np.float32)
        print(f"📊 Array shape before normalization: {img_array.shape}")
        print(f"📊 Array dtype: {img_array.dtype}")
        print(f"📊 Array range before normalization: [{img_array.min()}, {img_array.max()}]")
        
        img_array = img_array / 255.0  # Normalize to [0, 1]
        print(f"📊 Array range after normalization: [{img_array.min():.3f}, {img_array.max():.3f}]")
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        print(f"📊 Final array shape: {img_array.shape}")
        
        return img_array
        
    except Exception as e:
        print(f"❌ Error preprocessing image: {str(e)}")
        print(f"❌ Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        return None

def predict_image(image_path):
    """
    Make prediction on uploaded image
    
    Args:
        image_path (str): Path to the uploaded image
    
    Returns:
        dict: Prediction results with label, confidence, and probabilities
    """
    global model
    
    try:
        # Load model if not already loaded
        if model is None:
            print("🔄 Loading model...")
            model = load_model()
            if model is None:
                return {
                    'error': 'Model not available. Please ensure best_ai_face_detector.h5 exists.',
                    'success': False
                }
        
        # Preprocess image
        print(f"🖼️ Preprocessing image: {image_path}")
        img_array = preprocess_image(image_path)
        if img_array is None:
            return {
                'error': 'Failed to process image. Please ensure it\'s a valid image file.',
                'success': False
            }
        
        print(f"📊 Image array shape: {img_array.shape}")
        print(f"📊 Image array dtype: {img_array.dtype}")
        print(f"📊 Image array range: [{img_array.min():.3f}, {img_array.max():.3f}]")
        
        # Make prediction
        print("🔮 Making prediction...")
        predictions = model.predict(img_array, verbose=0)
        print(f"📈 Raw predictions: {predictions}")
        print(f"📈 Predictions shape: {predictions.shape}")
        
        # Validate predictions
        if predictions is None or len(predictions) == 0:
            return {
                'error': 'Model returned empty predictions',
                'success': False
            }
        
        if len(predictions[0]) != 2:
            return {
                'error': f'Model returned unexpected output shape: {predictions.shape}. Expected 2 classes.',
                'success': False
            }
        
        # Get results
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx]
        predicted_label = config.CLASS_NAMES[predicted_class_idx]
        
        # Calculate probabilities for both classes (convert to Python float)
        ai_prob = float(predictions[0][0] * 100)
        real_prob = float(predictions[0][1] * 100)
        
        print(f"✅ Prediction: {predicted_label} ({float(confidence * 100):.2f}%)")
        print(f"📊 AI: {ai_prob:.2f}%, Real: {real_prob:.2f}%")
        
        # Format result message
        confidence_percent = float(confidence * 100)
        if predicted_label == 'real':
            result_message = f"✅ Real Face ({confidence_percent:.2f}%)"
            result_class = "real"
        else:
            result_message = f"🤖 AI-Generated Face ({confidence_percent:.2f}%)"
            result_class = "ai"
        
        result = {
            'success': True,
            'label': predicted_label,
            'confidence': confidence_percent,
            'message': result_message,
            'class': result_class,
            'probabilities': {
                'ai': ai_prob,
                'real': real_prob
            }
        }
        
        # Save to user's analysis history if user is logged in
        if 'user_id' in session:
            try:
                # Ensure image_path is in the result for history saving
                if 'image_path' not in result:
                    # Extract relative path from full path
                    if 'static/uploads' in image_path:
                        result['image_path'] = image_path.split('static/')[-1]
                    else:
                        result['image_path'] = f'uploads/{os.path.basename(image_path)}'
                
                save_analysis_to_history(
                    session['user_id'], 
                    os.path.basename(image_path), 
                    result
                )
            except Exception as e:
                print(f"⚠️ Failed to save analysis to history: {str(e)}")
        
        return result
        
    except Exception as e:
        print(f"❌ Error during prediction: {str(e)}")
        print(f"❌ Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        return {
            'error': f'Prediction failed: {str(e)}',
            'success': False
        }

@app.route('/auth')
def auth_page():
    """Authentication page (login/signup)"""
    
    # If user is already logged in, redirect to main app
    if 'user_id' in session:
        return redirect(url_for('index'))
    
    return render_template('auth.html')

@app.route('/login', methods=['POST'])
def login():
    """Handle user login"""
    
    email = request.form.get('email')
    password = request.form.get('password')
    remember = request.form.get('remember')
    
    if not email or not password:
        flash('Please fill in all required fields.', 'error')
        return redirect(url_for('auth_page'))
    
    success, result = authenticate_user(email, password)
    
    if success:
        # Set session
        session['user_id'] = result['id']
        session['user_name'] = result['name']
        session['user_email'] = result['email']
        
        if remember:
            session.permanent = True
        
        flash(f'Welcome back, {result["name"]}!', 'success')
        return redirect(url_for('index'))
    else:
        flash(result, 'error')
        return redirect(url_for('auth_page'))

@app.route('/signup', methods=['POST'])
def signup():
    """Handle user registration"""
    
    name = request.form.get('name')
    email = request.form.get('email')
    mobile = request.form.get('mobile', '')
    password = request.form.get('password')
    confirm_password = request.form.get('confirm_password')
    
    # Validation
    if not all([name, email, password, confirm_password]):
        flash('Please fill in all required fields.', 'error')
        return redirect(url_for('auth_page'))
    
    if password != confirm_password:
        flash('Passwords do not match.', 'error')
        return redirect(url_for('auth_page'))
    
    if len(password) < 6:
        flash('Password must be at least 6 characters long.', 'error')
        return redirect(url_for('auth_page'))
    
    success, result = create_user(name, email, mobile, password)
    
    if success:
        flash('Account created successfully! Please log in.', 'success')
        return redirect(url_for('auth_page'))
    else:
        flash(result, 'error')
        return redirect(url_for('auth_page'))

@app.route('/logout')
def logout():
    """Handle user logout"""
    
    user_name = session.get('user_name', 'User')
    session.clear()
    flash(f'Goodbye, {user_name}! You have been logged out.', 'success')
    return redirect(url_for('auth_page'))

@app.route('/', methods=['GET', 'POST'])
@login_required
def index():
    """
    Main route handling both GET and POST requests (protected)
    
    GET: Display upload form
    POST: Process uploaded image and return prediction
    """
    
    if request.method == 'GET':
        # Display upload form
        return render_template('index.html', user_name=session.get('user_name'))
    
    elif request.method == 'POST':
        # Check if file was uploaded
        if 'file' not in request.files:
            flash('No file selected. Please choose an image to upload.', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        
        # Check if file was actually selected
        if file.filename == '':
            flash('No file selected. Please choose an image to upload.', 'error')
            return redirect(request.url)
        
        # Process uploaded file
        if file and allowed_file(file.filename):
            try:
                # Secure the filename and save
                filename = secure_filename(file.filename)
                
                # Add timestamp to avoid filename conflicts
                import time
                timestamp = str(int(time.time()))
                name, ext = os.path.splitext(filename)
                filename = f"{name}_{timestamp}{ext}"
                
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                # Make prediction
                result = predict_image(filepath)
                
                if result['success']:
                    # Store the permanent image path for history
                    result['image_path'] = f'uploads/{filename}'
                    
                    # Success - show results
                    return render_template('index.html', 
                                         prediction=result,
                                         image_url=url_for('static', filename=f'uploads/{filename}'),
                                         filename=filename)
                else:
                    # Prediction failed
                    flash(result['error'], 'error')
                    # Clean up uploaded file
                    if os.path.exists(filepath):
                        os.remove(filepath)
                    return redirect(request.url)
                    
            except Exception as e:
                flash(f'Error processing file: {str(e)}', 'error')
                return redirect(request.url)
        
        else:
            # Invalid file type
            flash('Invalid file type. Please upload an image file (PNG, JPG, JPEG, GIF, BMP, TIFF, WebP).', 'error')
            return redirect(request.url)

@app.route('/api/history', methods=['GET'])
@login_required
def get_user_history():
    """Get user's analysis history"""
    
    try:
        user_id = session.get('user_id')
        history = get_user_analysis_history(user_id)
        
        # Convert MongoDB documents to JSON-serializable format
        formatted_history = []
        for item in history:
            # Get image path, fallback to filename if not available
            image_path = item.get('image_path', f'uploads/{item["image_filename"]}')
            
            formatted_item = {
                'id': str(item['_id']),
                'filename': item['image_filename'],
                'image_path': image_path,
                'prediction': item['prediction'],
                'timestamp': item['timestamp'].isoformat() if hasattr(item['timestamp'], 'isoformat') else str(item['timestamp'])
            }
            formatted_history.append(formatted_item)
        
        return jsonify({
            'success': True,
            'history': formatted_history
        })
        
    except Exception as e:
        print(f"❌ Error getting user history: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/history/<history_id>', methods=['DELETE'])
@login_required
def delete_history_item(history_id):
    """Delete a specific history item"""
    
    try:
        user_id = session.get('user_id')
        
        if use_local_storage:
            # Use SQLite database
            import sqlite3
            conn = sqlite3.connect('genreai_local.db')
            cursor = conn.cursor()
            
            cursor.execute("DELETE FROM analysis_history WHERE id = ? AND user_id = ?", 
                         (history_id, user_id))
            deleted_count = cursor.rowcount
            conn.commit()
            conn.close()
            
            if deleted_count > 0:
                print(f"✅ History item deleted from SQLite: {history_id}")
                return jsonify({
                    'success': True,
                    'message': 'History item deleted successfully'
                })
            else:
                return jsonify({
                    'success': False,
                    'error': 'History item not found or access denied'
                }), 404
                
        else:
            # Use MongoDB
            if db is None:
                return jsonify({
                    'success': False,
                    'error': 'Database connection not available'
                }), 500
                
            # Delete the specific history item for this user
            result = db.analysis_history.delete_one({
                '_id': ObjectId(history_id),
                'user_id': user_id  # Ensure user can only delete their own items
            })
            
            if result.deleted_count > 0:
                print(f"✅ History item deleted from MongoDB: {history_id}")
                return jsonify({
                    'success': True,
                    'message': 'History item deleted successfully'
                })
            else:
                return jsonify({
                    'success': False,
                    'error': 'History item not found or access denied'
                }), 404
            
    except Exception as e:
        print(f"❌ Error deleting history item: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/history', methods=['DELETE'])
@login_required
def clear_all_history():
    """Clear all history for the current user"""
    
    try:
        user_id = session.get('user_id')
        
        if use_local_storage:
            # Use SQLite database
            import sqlite3
            conn = sqlite3.connect('genreai_local.db')
            cursor = conn.cursor()
            
            cursor.execute("DELETE FROM analysis_history WHERE user_id = ?", (user_id,))
            deleted_count = cursor.rowcount
            conn.commit()
            conn.close()
            
            print(f"✅ Cleared {deleted_count} history items from SQLite for user: {user_id}")
            return jsonify({
                'success': True,
                'message': f'Cleared {deleted_count} history items',
                'deleted_count': deleted_count
            })
            
        else:
            # Use MongoDB
            if db is None:
                return jsonify({
                    'success': False,
                    'error': 'Database connection not available'
                }), 500
                
            # Delete all history items for this user
            result = db.analysis_history.delete_many({
                'user_id': user_id
            })
            
            print(f"✅ Cleared {result.deleted_count} history items from MongoDB for user: {user_id}")
            return jsonify({
                'success': True,
                'message': f'Cleared {result.deleted_count} history items',
                'deleted_count': result.deleted_count
            })
        
    except Exception as e:
        print(f"❌ Error clearing history: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/predict', methods=['POST'])
@login_required
def api_predict():
    """
    API endpoint for programmatic access
    
    Returns:
        JSON response with prediction results
    """
    
    print("🔍 API predict endpoint called")
    
    if 'file' not in request.files:
        print("❌ No file in request")
        return jsonify({'error': 'No file provided', 'success': False}), 400
    
    file = request.files['file']
    print(f"📂 File received: {file.filename}")
    
    if file.filename == '':
        print("❌ Empty filename")
        return jsonify({'error': 'No file selected', 'success': False}), 400
    
    if not allowed_file(file.filename):
        print(f"❌ Invalid file type: {file.filename}")
        return jsonify({'error': 'Invalid file type', 'success': False}), 400
    
    try:
        print("💾 Saving temporary file...")
        # Save temporary file
        filename = secure_filename(file.filename)
        import time
        timestamp = str(int(time.time()))
        name, ext = os.path.splitext(filename)
        filename = f"api_{name}_{timestamp}{ext}"
        
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        print(f"📁 Saving to: {filepath}")
        file.save(filepath)
        print("✅ File saved successfully")
        
        # Make prediction
        print("🔮 Making prediction...")
        result = predict_image(filepath)
        print(f"📊 Prediction result: {result}")
        
        # Store the permanent image path for history (don't delete the file)
        if result['success']:
            result['image_path'] = f'uploads/{filename}'
            print(f"✅ Image saved permanently at: {result['image_path']}")
        else:
            # Only delete file if prediction failed
            if os.path.exists(filepath):
                os.remove(filepath)
                print("🗑️ Failed prediction file cleaned up")
        
        if result['success']:
            print("✅ Returning successful result")
            return jsonify(result), 200
        else:
            print("❌ Returning error result")
            return jsonify(result), 500
            
    except Exception as e:
        print(f"❌ Exception in api_predict: {str(e)}")
        print(f"❌ Exception type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        
        # Clean up file if it exists
        try:
            if 'filepath' in locals() and os.path.exists(filepath):
                os.remove(filepath)
                print("🗑️ Cleaned up file after error")
        except:
            pass
            
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files"""
    try:
        return app.send_static_file(f'uploads/{filename}')
    except Exception as e:
        print(f"❌ Error serving file {filename}: {str(e)}")
        # Return placeholder image if file not found
        return app.send_static_file('uploads/placeholder.jpg')



@app.route('/health')
def health_check():
    """
    Health check endpoint
    
    Returns:
        JSON response with application status
    """
    
    model_status = model is not None
    
    # Test model if loaded
    model_test_result = None
    if model_status:
        try:
            dummy_input = np.random.random((1, config.IMG_SIZE, config.IMG_SIZE, 3)).astype(np.float32)
            dummy_output = model.predict(dummy_input, verbose=0)
            model_test_result = f"Model test successful - Output shape: {dummy_output.shape}"
        except Exception as e:
            model_test_result = f"Model test failed: {str(e)}"
            model_status = False
    
    return jsonify({
        'status': 'healthy' if model_status else 'degraded',
        'model_loaded': model is not None,
        'model_working': model_status,
        'model_test': model_test_result,
        'upload_folder_exists': os.path.exists(config.UPLOAD_FOLDER),
        'tensorflow_version': tf.__version__,
        'config': {
            'img_size': config.IMG_SIZE,
            'class_names': config.CLASS_NAMES,
            'model_path': config.MODEL_PATH
        }
    })

@app.route('/test-model')
def test_model():
    """
    Test model endpoint for debugging
    """
    
    print("🧪 Test model endpoint called")
    
    try:
        # Load model if not loaded
        global model
        if model is None:
            print("🔄 Loading model for test...")
            model = load_model()
        
        if model is None:
            print("❌ Model not available for test")
            return jsonify({'error': 'Model not available', 'success': False}), 500
        
        print("🧪 Testing with dummy data...")
        # Test with dummy data
        dummy_input = np.random.random((1, config.IMG_SIZE, config.IMG_SIZE, 3)).astype(np.float32)
        predictions = model.predict(dummy_input, verbose=0)
        
        print("✅ Test successful!")
        return jsonify({
            'success': True,
            'model_loaded': True,
            'input_shape': [int(x) for x in dummy_input.shape],
            'output_shape': [int(x) for x in predictions.shape],
            'predictions': [[float(x) for x in row] for row in predictions],
            'model_info': {
                'input_shape': str(model.input_shape),
                'output_shape': str(model.output_shape),
                'parameters': int(model.count_params())
            }
        })
        
    except Exception as e:
        print(f"❌ Test model failed: {str(e)}")
        print(f"❌ Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        
        return jsonify({
            'success': False,
            'error': str(e),
            'error_type': type(e).__name__
        }), 500

@app.route('/debug')
def debug_info():
    """
    Debug information endpoint
    """
    
    model_info = {}
    if os.path.exists(config.MODEL_PATH):
        file_size = os.path.getsize(config.MODEL_PATH)
        model_info = {
            'exists': True,
            'size_bytes': file_size,
            'size_mb': round(file_size / (1024*1024), 2),
            'readable': True
        }
        
        # Test if file is readable
        try:
            with open(config.MODEL_PATH, 'rb') as f:
                f.read(100)
        except Exception as e:
            model_info['readable'] = False
            model_info['read_error'] = str(e)
    else:
        model_info = {'exists': False}
    
    return jsonify({
        'flask_working': True,
        'tensorflow_version': tf.__version__,
        'model_path': config.MODEL_PATH,
        'model_file_info': model_info,
        'upload_folder': config.UPLOAD_FOLDER,
        'upload_folder_exists': os.path.exists(config.UPLOAD_FOLDER),
        'model_loaded': model is not None,
        'current_directory': os.getcwd(),
        'config': {
            'img_size': config.IMG_SIZE,
            'class_names': config.CLASS_NAMES,
            'max_file_size': config.MAX_FILE_SIZE,
            'allowed_extensions': list(config.ALLOWED_EXTENSIONS)
        }
    })

@app.route('/model-status')
def model_status():
    """
    Check model loading status
    """
    
    try:
        # Try to load model
        test_model = load_model()
        
        if test_model is not None:
            return jsonify({
                'status': 'success',
                'message': 'Model loaded successfully',
                'model_info': {
                    'input_shape': str(test_model.input_shape),
                    'output_shape': str(test_model.output_shape),
                    'parameters': test_model.count_params()
                }
            })
        else:
            return jsonify({
                'status': 'error',
                'message': 'Model failed to load',
                'suggestions': [
                    'Check if best_ai_face_detector.h5 exists',
                    'Install dependencies: pip install -r requirements.txt',
                    'Check TensorFlow version compatibility',
                    'Verify model file is not corrupted'
                ]
            }), 500
            
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e),
            'error_type': type(e).__name__
        }), 500

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    flash('File too large. Please upload an image smaller than 16MB.', 'error')
    return redirect(url_for('index'))

@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return render_template('index.html', error='Page not found'), 404

@app.errorhandler(500)
def server_error(e):
    """Handle 500 errors"""
    return render_template('index.html', error='Internal server error'), 500

# Add a route to redirect root to auth if not logged in
@app.route('/app')
@login_required
def main_app():
    """Redirect to main app (for explicit access)"""
    return redirect(url_for('index'))

# Update the root route to redirect to auth
@app.before_request
def check_auth():
    """Check authentication for protected routes"""
    
    # Allow access to auth routes without login
    allowed_routes = ['auth_page', 'login', 'signup', 'static']
    
    if request.endpoint in allowed_routes:
        return
    
    # Redirect to auth if not logged in and trying to access protected routes
    if 'user_id' not in session and request.endpoint not in ['auth_page', 'login', 'signup']:
        return redirect(url_for('auth_page'))

if __name__ == '__main__':
    print("🚀 Starting GenReAI - AI vs Real Face Detection Web App")
    print("=" * 60)
    
    # Load model at startup
    print("Loading AI model...")
    load_model()
    
    if model is None:
        print("⚠️ Warning: Model not loaded. Please ensure 'best_ai_face_detector.h5' exists.")
        print("The app will still start, but predictions will fail until the model is available.")
    
    print(f"📁 Upload folder: {config.UPLOAD_FOLDER}")
    print(f"🔧 Max file size: {config.MAX_FILE_SIZE / (1024*1024):.0f}MB")
    print(f"📝 Allowed extensions: {', '.join(config.ALLOWED_EXTENSIONS)}")
    print(f"🗄️ Database: genreai_users.db")
    
    print("\n🌐 Starting Flask development server...")
    print("🔐 Authentication: ENABLED")
    print("📱 Open your browser and go to: http://localhost:5000")
    print("📝 First time? You'll be redirected to create an account")
    print("Press Ctrl+C to stop the server")
    print("=" * 60)
    
    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)