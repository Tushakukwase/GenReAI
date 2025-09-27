#!/usr/bin/env python3
"""
AI vs Real Human Face Classification using EfficientNetV2
=========================================================

This project classifies AI-generated human faces vs real human faces using
transfer learning with EfficientNetV2 (pretrained on ImageNet).

Dataset structure expected:
dataset/
├── train/
│   ├── real/
│   └── ai/
└── val/
    ├── real/
    └── ai/

Author: Kiro AI Assistant
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration parameters for the model"""
    
    # Dataset paths
    DATASET_PATH = "dataset"  # Change this to your dataset path
    TRAIN_PATH = os.path.join(DATASET_PATH, "train")
    VAL_PATH = os.path.join(DATASET_PATH, "val")
    
    # Model parameters
    IMG_SIZE = 224  # EfficientNetV2 input size
    BATCH_SIZE = 32
    EPOCHS = 20
    LEARNING_RATE = 0.001
    
    # Training parameters
    PATIENCE = 5  # Early stopping patience
    MODEL_SAVE_PATH = "best_ai_face_detector.h5"
    
    # Class names
    CLASS_NAMES = ['ai', 'real']  # Alphabetical order (important for consistency)

config = Config()

# ============================================================================
# DATA PREPROCESSING AND AUGMENTATION
# ============================================================================

def create_data_generators():
    """
    Create data generators with preprocessing and augmentation
    
    Returns:
        train_generator: Training data generator with augmentation
        val_generator: Validation data generator (no augmentation)
    """
    
    # Training data augmentation - helps prevent overfitting
    train_datagen = ImageDataGenerator(
        rescale=1./255,  # Normalize pixel values to [0,1]
        rotation_range=20,  # Random rotation up to 20 degrees
        width_shift_range=0.1,  # Random horizontal shift
        height_shift_range=0.1,  # Random vertical shift
        horizontal_flip=True,  # Random horizontal flip
        brightness_range=[0.8, 1.2],  # Random brightness adjustment
        zoom_range=0.1,  # Random zoom
        fill_mode='nearest'  # Fill strategy for transformations
    )
    
    # Validation data - only rescaling (no augmentation)
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    # Create training generator
    train_generator = train_datagen.flow_from_directory(
        config.TRAIN_PATH,
        target_size=(config.IMG_SIZE, config.IMG_SIZE),
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',  # One-hot encoding
        classes=config.CLASS_NAMES,  # Ensure consistent class order
        shuffle=True,
        seed=42
    )
    
    # Create validation generator
    val_generator = val_datagen.flow_from_directory(
        config.VAL_PATH,
        target_size=(config.IMG_SIZE, config.IMG_SIZE),
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',
        classes=config.CLASS_NAMES,
        shuffle=False,  # Don't shuffle validation data
        seed=42
    )
    
    print(f"Training samples: {train_generator.samples}")
    print(f"Validation samples: {val_generator.samples}")
    print(f"Class indices: {train_generator.class_indices}")
    
    return train_generator, val_generator

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

def create_model():
    """
    Create EfficientNetV2 model with custom classification head
    
    Returns:
        model: Compiled Keras model
    """
    
    # Load pretrained EfficientNetV2B0 (without top classification layer)
    base_model = EfficientNetV2B0(
        weights='imagenet',  # Pretrained on ImageNet
        include_top=False,   # Exclude final classification layer
        input_shape=(config.IMG_SIZE, config.IMG_SIZE, 3)
    )
    
    # Freeze base model layers initially (transfer learning)
    base_model.trainable = False
    
    # Add custom classification head
    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),  # Global average pooling
        layers.Dropout(0.3),  # Dropout for regularization
        layers.Dense(128, activation='relu'),  # Dense layer with ReLU
        layers.Dropout(0.2),  # Another dropout layer
        layers.Dense(2, activation='softmax')  # Output layer (2 classes)
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Model created successfully!")
    print(f"Total parameters: {model.count_params():,}")
    print(f"Trainable parameters: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")
    
    return model

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_model(model, train_generator, val_generator):
    """
    Train the model with callbacks
    
    Args:
        model: Keras model to train
        train_generator: Training data generator
        val_generator: Validation data generator
    
    Returns:
        history: Training history
    """
    
    # Define callbacks
    callbacks = [
        # Early stopping to prevent overfitting
        EarlyStopping(
            monitor='val_accuracy',
            patience=config.PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Save best model
        ModelCheckpoint(
            config.MODEL_SAVE_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        
        # Reduce learning rate on plateau
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    print("Starting training...")
    print("Phase 1: Training with frozen base model")
    
    # Phase 1: Train with frozen base model
    history = model.fit(
        train_generator,
        epochs=config.EPOCHS // 2,  # Train for half the epochs first
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Phase 2: Fine-tuning - unfreeze some layers of base model
    print("\nPhase 2: Fine-tuning with unfrozen layers")
    
    # Unfreeze the top layers of the base model
    base_model = model.layers[0]
    base_model.trainable = True
    
    # Fine-tune from this layer onwards
    fine_tune_at = len(base_model.layers) - 20
    
    # Freeze all layers before fine_tune_at
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    
    # Recompile with lower learning rate for fine-tuning
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE/10),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Continue training
    history_fine = model.fit(
        train_generator,
        epochs=config.EPOCHS,
        initial_epoch=len(history.history['loss']),
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Combine histories
    for key in history.history:
        history.history[key].extend(history_fine.history[key])
    
    return history

def plot_training_history(history):
    """
    Plot training and validation accuracy/loss
    
    Args:
        history: Training history from model.fit()
    """
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy', color='blue')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', color='red')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss', color='blue')
    ax2.plot(history.history['val_loss'], label='Validation Loss', color='red')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

# ============================================================================
# EVALUATION FUNCTIONS
# ============================================================================

def evaluate_model(model, val_generator):
    """
    Evaluate model performance on validation set
    
    Args:
        model: Trained Keras model
        val_generator: Validation data generator
    """
    
    print("Evaluating model on validation set...")
    
    # Get predictions
    val_generator.reset()  # Reset generator
    predictions = model.predict(val_generator, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    
    # Get true labels
    true_classes = val_generator.classes
    
    # Classification report
    print("\nClassification Report:")
    print("=" * 50)
    report = classification_report(
        true_classes, 
        predicted_classes, 
        target_names=config.CLASS_NAMES,
        digits=4
    )
    print(report)
    
    # Confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=config.CLASS_NAMES,
        yticklabels=config.CLASS_NAMES
    )
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Calculate accuracy
    accuracy = np.sum(predicted_classes == true_classes) / len(true_classes)
    print(f"\nValidation Accuracy: {accuracy:.4f}")

# ============================================================================
# PREDICTION FUNCTIONS
# ============================================================================

def predict_image(image_path, model=None):
    """
    Predict if a single image contains a real or AI-generated face
    
    Args:
        image_path (str): Path to the image file
        model: Trained model (if None, loads from saved model)
    
    Returns:
        tuple: (prediction_label, confidence_score)
    """
    
    # Load model if not provided
    if model is None:
        if not os.path.exists(config.MODEL_SAVE_PATH):
            raise FileNotFoundError(f"Model file not found: {config.MODEL_SAVE_PATH}")
        model = keras.models.load_model(config.MODEL_SAVE_PATH)
    
    # Load and preprocess image
    try:
        img = keras.preprocessing.image.load_img(
            image_path, 
            target_size=(config.IMG_SIZE, config.IMG_SIZE)
        )
        img_array = keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        img_array = img_array / 255.0  # Normalize
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]
        
        # Get label
        label = config.CLASS_NAMES[predicted_class]
        
        # Print result with emoji
        if label == 'real':
            print(f"Real Face ✅ (Confidence: {confidence:.2%})")
        else:
            print(f"AI-Generated Face 🤖 (Confidence: {confidence:.2%})")
        
        return label, confidence
        
    except Exception as e:
        print(f"Error processing image {image_path}: {str(e)}")
        return None, None

def batch_predict(image_folder, model=None):
    """
    Predict multiple images in a folder
    
    Args:
        image_folder (str): Path to folder containing images
        model: Trained model (if None, loads from saved model)
    """
    
    # Load model if not provided
    if model is None:
        if not os.path.exists(config.MODEL_SAVE_PATH):
            raise FileNotFoundError(f"Model file not found: {config.MODEL_SAVE_PATH}")
        model = keras.models.load_model(config.MODEL_SAVE_PATH)
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    
    for file in os.listdir(image_folder):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_files.append(os.path.join(image_folder, file))
    
    print(f"Found {len(image_files)} images to process...")
    
    # Process each image
    results = []
    for image_path in image_files:
        print(f"\nProcessing: {os.path.basename(image_path)}")
        label, confidence = predict_image(image_path, model)
        if label is not None:
            results.append((image_path, label, confidence))
    
    return results

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main function to run the complete pipeline"""
    
    print("🚀 AI vs Real Face Classification Project")
    print("=" * 50)
    
    # Check if dataset exists
    if not os.path.exists(config.DATASET_PATH):
        print(f"❌ Dataset not found at: {config.DATASET_PATH}")
        print("Please ensure your dataset follows this structure:")
        print("dataset/")
        print("├── train/")
        print("│   ├── real/")
        print("│   └── ai/")
        print("└── val/")
        print("    ├── real/")
        print("    └── ai/")
        return
    
    try:
        # 1. Create data generators
        print("\n📁 Loading and preprocessing data...")
        train_gen, val_gen = create_data_generators()
        
        # 2. Create model
        print("\n🏗️ Building model...")
        model = create_model()
        
        # 3. Train model
        print("\n🎯 Training model...")
        history = train_model(model, train_gen, val_gen)
        
        # 4. Plot training history
        print("\n📊 Plotting training history...")
        plot_training_history(history)
        
        # 5. Evaluate model
        print("\n📈 Evaluating model...")
        evaluate_model(model, val_gen)
        
        print(f"\n✅ Training completed! Best model saved as: {config.MODEL_SAVE_PATH}")
        print("\n🔍 You can now use predict_image('path/to/image.jpg') to classify new images!")
        
    except Exception as e:
        print(f"❌ Error during execution: {str(e)}")
        raise

if __name__ == "__main__":
    main()

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

"""
Example usage after training:

# Predict single image
predict_image("test_image.jpg")

# Predict multiple images in a folder
results = batch_predict("test_images/")

# Load saved model for inference only
model = keras.models.load_model("best_ai_face_detector.h5")
predict_image("new_image.jpg", model)
"""