# app.py
import os
import numpy as np
import cv2
import joblib
from flask import Flask, request, render_template, redirect, url_for
from tensorflow.keras.models import load_model

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load the trained 1D CNN model
model = load_model('model/parkinson_1dcnn_model.h5')
sift = cv2.SIFT_create()

def extract_features(image_path):
    """Extracts SIFT descriptors from an image and returns a fixed-size feature vector."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    
    keypoints, descriptors = sift.detectAndCompute(img, None)
    if descriptors is None:
        return np.zeros((128,))
    
    return descriptors.mean(axis=0)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(url_for('index'))
    
    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))
    
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(file_path)
    
    # Extract SIFT features and reshape for the model
    features = extract_features(file_path)
    if features is None:
        return "Error processing image", 400
    
    features = features.reshape(1, 128, 1)  # Reshape for the 1D CNN model

    # Predict using the model
    prediction = model.predict(features)
    label = "Parkinson's Detected" if prediction[0][0] > 0.5 else "Healthy"

    return render_template('result.html', label=label)

if __name__ == '__main__':
    app.run(debug=True)
