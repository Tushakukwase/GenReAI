# GenReAI - AI vs Real Face Detection Web App

A complete Flask web application with MongoDB Atlas integration that uses deep learning to classify whether uploaded face images are real or AI-generated.

## Features

🤖 **AI-Powered Detection**: Uses a trained deep learning model (EfficientNetV2/XceptionNet) to classify faces
🔐 **User Authentication**: Complete login/signup system with MongoDB Atlas
🌐 **Modern Web Interface**: Beautiful, responsive UI with dark theme
📊 **Analysis History**: Persistent user history stored in MongoDB
📱 **Mobile Friendly**: Responsive design that works on all devices
🚀 **Real-time Results**: AJAX-powered predictions with animations

## Project Structure

```
genreai-web-app/
├── app.py                    # Flask backend with MongoDB integration
├── templates/
│   ├── auth.html            # Login/Signup page
│   └── index.html           # Main AI detection interface
├── static/
│   ├── uploads/             # Directory for uploaded images
│   └── LoginImg.jpeg        # Login page background image
├── best_ai_face_detector.h5 # Trained model file (required)
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Installation & Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Add Required Files

- Place your trained model file named `best_ai_face_detector.h5` in the project root
- Add `LoginImg.jpeg` to the `static/` directory for the login page background

### 3. MongoDB Atlas Setup

The app is configured to connect to MongoDB Atlas with these credentials:
- **URI**: `mongodb+srv://genreai.o75eidq.mongodb.net/`
- **Username**: `tusharkukwase24_db_user`
- **Password**: `f6ZbbctHbhutmOW2`
- **Database**: `genreai_db`

### 4. Run the Application

```bash
python app.py
```

The application will start on `http://localhost:5000`

## Usage Flow

### 1. Authentication
1. Visit `http://localhost:5000` - you'll be redirected to the auth page
2. **Sign Up**: Create a new account with name, email, mobile, and password
3. **Login**: Use your email and password to access the app
4. **Remember Me**: Option to stay logged in

### 2. AI Face Detection
1. After login, you'll see the main detection interface
2. Upload an image by clicking "Choose Image" or drag & drop
3. Analysis starts automatically after upload
4. View results with confidence scores and probability breakdown
5. Your analysis history is saved and displayed in the sidebar

### 3. User Features
- **Analysis History**: View all your previous analyses in the sidebar
- **User Profile**: See your name and account info
- **Logout**: Secure logout functionality

## Database Collections

The app creates these MongoDB collections:

### Users Collection
```json
{
  "_id": ObjectId,
  "name": "User Name",
  "email": "user@example.com",
  "mobile": "+1234567890",
  "password_hash": "hashed_password",
  "created_at": ISODate,
  "last_login": ISODate,
  "is_active": true,
  "profile": {
    "avatar": null,
    "bio": "",
    "preferences": {
      "theme": "dark",
      "notifications": true
    }
  }
}
```

### Analysis History Collection
```json
{
  "_id": ObjectId,
  "user_id": "user_object_id",
  "image_filename": "image.jpg",
  "prediction": {
    "class": "real",
    "confidence": 87.45,
    "probabilities": {
      "ai": 12.55,
      "real": 87.45
    },
    "message": "✅ Real Face (87.45%)"
  },
  "timestamp": ISODate,
  "model_version": "v1.0"
}
```

## API Endpoints

### Authentication
- `GET /auth` - Login/Signup page
- `POST /login` - User login
- `POST /signup` - User registration
- `GET /logout` - User logout

### Main Application
- `GET /` - Main AI detection interface (protected)
- `POST /api/predict` - Image analysis endpoint (protected)
- `GET /api/history` - Get user's analysis history (protected)

### Utility
- `GET /health` - Health check endpoint
- `GET /test-model` - Model testing endpoint
- `GET /debug` - Debug information

## Security Features

- **Password Hashing**: Secure password storage using Werkzeug
- **Session Management**: Flask sessions with MongoDB integration
- **Route Protection**: Login required for all main features
- **Input Validation**: File type, size, and form validation
- **MongoDB Indexes**: Optimized database queries

## Configuration

Key configuration in `app.py`:

```python
# MongoDB Atlas Configuration
MONGODB_URI = "mongodb+srv://tusharkukwase24_db_user:f6ZbbctHbhutmOW2@genreai.o75eidq.mongodb.net/"
DATABASE_NAME = "genreai_db"

# Model Configuration
MODEL_PATH = 'best_ai_face_detector.h5'
IMG_SIZE = 224  # Model input size
CLASS_NAMES = ['ai', 'real']  # Must match training order
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB max file size
```

## Supported File Formats

- PNG, JPG/JPEG, GIF, BMP, TIFF, WebP
- Maximum file size: 16MB

## Development

### Running in Development Mode
```bash
python app.py
```

### Production Deployment
1. Update MongoDB credentials for production
2. Set `debug=False` in `app.run()`
3. Use a production WSGI server like Gunicorn
4. Set up proper environment variables for sensitive data

## Troubleshooting

### MongoDB Connection Issues
- Verify MongoDB Atlas credentials
- Check network connectivity
- Ensure IP address is whitelisted in MongoDB Atlas

### Model Loading Issues
- Ensure `best_ai_face_detector.h5` exists in project root
- Check TensorFlow version compatibility
- Verify sufficient RAM for model loading

### Authentication Issues
- Check MongoDB connection
- Verify user collection indexes
- Clear browser cookies/session data

## License

This project is open source and available under the MIT License.# GenReAI
# GenReAI
# GenReAI
# GenReAI
# GenReAI
