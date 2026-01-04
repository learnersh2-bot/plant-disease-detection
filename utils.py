import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import cv2
import os
from PIL import Image
import json

# Complete PlantVillage disease classes
DISEASE_CLASSES = [
    'Healthy', 'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust',
    'Apple___healthy', 'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew',
    'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
    'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

def create_cnn_model(input_shape=(224, 224, 3), num_classes=len(DISEASE_CLASSES)):
    """Create robust CNN model for plant disease detection"""
    model = keras.Sequential([
        layers.Conv2D(32, 3, activation='relu', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        
        layers.Conv2D(64, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        
        layers.Conv2D(128, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        
        layers.Conv2D(256, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def load_model():
    """Load existing model or create new one"""
    model_path = 'model/plant_disease_model.h5'
    os.makedirs('model', exist_ok=True)
    
    if os.path.exists(model_path):
        return keras.models.load_model(model_path)
    
    # Create basic model
    model = create_cnn_model()
    model.save(model_path)
    print(f"Created new model at {model_path}")
    print("For best results, train with: python train_model.py")
    return model

def preprocess_image(image, target_size=(224, 224)):
    """Preprocess image for model prediction"""
    # Resize maintaining aspect ratio
    h, w = image.shape[:2]
    scale = min(target_size[0]/w, target_size[1]/h)
    new_w, new_h = int(w * scale), int(h * scale)
    image = cv2.resize(image, (new_w, new_h))
    
    # Pad to exact size
    pad_img = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
    pad_img[:new_h, :new_w] = image
    image = pad_img
    
    # Normalize
    image = image.astype(np.float32) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

def predict_disease(model, image):
    """Get disease prediction with confidence"""
    predictions = model.predict(image, verbose=0)
    class_idx = np.argmax(predictions[0])
    confidence = predictions[0][class_idx] * 100
    disease_name = DISEASE_CLASSES[class_idx]
    return disease_name, confidence

def is_leaf_image(image):
    """Advanced leaf detection using color analysis and texture"""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    
    # Green channel dominance (plants)
    green_mask = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))
    green_ratio = np.sum(green_mask > 0) / (image.shape[0] * image.shape[1])
    
    # Edge detection for leaf veins/structure
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edge_ratio = np.sum(edges > 0) / (image.shape[0] * image.shape[1])
    
    # Leaf criteria
    return green_ratio > 0.12 and 0.015 < edge_ratio < 0.15

def validate_image_format(filepath):
    """Check if image format is supported"""
    valid_ext = {'.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP'}
    return os.path.splitext(filepath)[1].lower() in valid_ext

def get_remedy(disease_name):
    """Get treatment recommendations"""
    remedies = {
        'Healthy': 'Plant is healthy. Continue regular care and monitoring.',
        'Apple___Apple_scab': 'Apply fungicide (captan or myclobutanil). Remove fallen leaves. Improve air circulation.',
        'Apple___Black_rot': 'Prune infected branches. Apply copper-based fungicide. Space trees properly.',
        'Apple___Cedar_apple_rust': 'Remove nearby cedar trees. Apply fungicide in early spring.',
        'Tomato___Early_blight': 'Apply chlorothalonil fungicide. Mulch around plants. Rotate crops 3 years.',
        'Tomato___Late_blight': 'Apply mancozeb immediately. Remove and destroy infected plants. Improve spacing.',
        'Potato___Early_blight': 'Apply fungicide weekly. Remove lower leaves. Rotate crops 3 years.',
        'Potato___Late_blight': 'Apply protective fungicide before rain. Destroy infected plants immediately.',
        'Corn_(maize)___Common_rust_': 'Apply fungicide if severe. Rotate crops. Plant resistant varieties.',
        'Grape___Black_rot': 'Apply mancozeb or captan. Remove infected clusters. Improve canopy airflow.'
    }
    
    key = disease_name.replace(' ', '_')
    return remedies.get(key, 'Consult local agricultural extension service for specific treatment recommendations.')
