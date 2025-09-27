#!/usr/bin/env python3
"""
Debug script to test model loading and prediction
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image

def test_model_loading():
    """Test if the model loads correctly"""
    
    model_path = "best_ai_face_detector.h5"
    
    print("🔍 Testing model loading...")
    
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return None
    
    try:
        print(f"📂 Loading model from: {model_path}")
        model = keras.models.load_model(model_path)
        print("✅ Model loaded successfully!")
        
        print(f"📊 Model info:")
        print(f"  - Input shape: {model.input_shape}")
        print(f"  - Output shape: {model.output_shape}")
        print(f"  - Total parameters: {model.count_params():,}")
        
        return model
        
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        print(f"Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        return None

def test_prediction(model, test_image_path=None):
    """Test prediction with a sample image"""
    
    if model is None:
        print("❌ No model available for testing")
        return
    
    # Use one of the existing test images if no path provided
    if test_image_path is None:
        test_images = ["v3_0025297.jpg", "v3_0058331.jpg", "v3_0416757.jpg", "v3_0744730.jpg"]
        for img in test_images:
            if os.path.exists(img):
                test_image_path = img
                break
    
    if test_image_path is None or not os.path.exists(test_image_path):
        print("❌ No test image found")
        return
    
    print(f"\n🖼️ Testing prediction with: {test_image_path}")
    
    try:
        # Load and preprocess image
        img = Image.open(test_image_path)
        print(f"  - Original image mode: {img.mode}")
        print(f"  - Original image size: {img.size}")
        
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
            print(f"  - Converted to RGB")
        
        # Resize to model input size (224x224 for EfficientNet)
        img_size = 224
        img = img.resize((img_size, img_size), Image.Resampling.LANCZOS)
        print(f"  - Resized to: {img.size}")
        
        # Convert to numpy array and normalize
        img_array = np.array(img, dtype=np.float32)
        img_array = img_array / 255.0  # Normalize to [0, 1]
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        
        print(f"  - Final array shape: {img_array.shape}")
        print(f"  - Array dtype: {img_array.dtype}")
        print(f"  - Array range: [{img_array.min():.3f}, {img_array.max():.3f}]")
        
        # Make prediction
        print("🔮 Making prediction...")
        predictions = model.predict(img_array, verbose=0)
        
        print(f"  - Raw predictions: {predictions}")
        print(f"  - Predictions shape: {predictions.shape}")
        
        # Get results
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx]
        
        class_names = ['ai', 'real']  # Must match training order
        predicted_label = class_names[predicted_class_idx]
        
        # Calculate probabilities for both classes
        ai_prob = predictions[0][0] * 100
        real_prob = predictions[0][1] * 100
        
        print(f"\n✅ Prediction Results:")
        print(f"  - Predicted class: {predicted_label}")
        print(f"  - Confidence: {confidence * 100:.2f}%")
        print(f"  - AI probability: {ai_prob:.2f}%")
        print(f"  - Real probability: {real_prob:.2f}%")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during prediction: {str(e)}")
        print(f"Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function"""
    
    print("🚀 AI Face Detector - Debug Script")
    print("=" * 50)
    
    # Test model loading
    model = test_model_loading()
    
    if model is not None:
        # Test prediction
        test_prediction(model)
    
    print("\n" + "=" * 50)
    print("Debug complete!")

if __name__ == "__main__":
    main()