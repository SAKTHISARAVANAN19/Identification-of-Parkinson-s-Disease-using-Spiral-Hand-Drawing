# ml_model.py
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Paths to training and testing directories
TRAIN_DIR = "C:\\Users\\sakth\\Downloads\\archive (2)\\spiral\\training"
TEST_DIR = "C:\\Users\\sakth\\Downloads\\archive (2)\\spiral\\testing"

# Initialize SIFT detector
sift = cv2.SIFT_create()

def extract_features(image_path):
    """Extracts SIFT descriptors from an image and returns a fixed-size feature vector."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    
    # Extract SIFT keypoints and descriptors
    keypoints, descriptors = sift.detectAndCompute(img, None)
    
    # If no descriptors are found, return an empty (zero) descriptor vector of shape (128,)
    if descriptors is None:
        return np.zeros(128)
    
    # Take the mean of descriptors if descriptors are found
    return descriptors.mean(axis=0)

def load_data(directory):
    """Loads data, extracts features, and returns feature vectors and labels."""
    features = []
    labels = []
    for label in ['healthy', 'parkinson']:
        folder_path = os.path.join(directory, label)
        for filename in os.listdir(folder_path):
            if filename.endswith('.png') or filename.endswith('.jpg'):
                image_path = os.path.join(folder_path, filename)
                descriptors = extract_features(image_path)
                if descriptors is not None:
                    features.append(descriptors)
                    labels.append(1 if label == 'parkinson' else 0)
    return np.array(features), np.array(labels)

# Load data
X_train, y_train = load_data(TRAIN_DIR)
X_test, y_test = load_data(TEST_DIR)

# Reshape data for 1D CNN
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# Define the 1D CNN model
def create_1d_cnn_model(input_shape):
    model = Sequential([
        Conv1D(64, 3, activation='relu', input_shape=input_shape),
        MaxPooling1D(2),
        Dropout(0.5),
        
        Conv1D(128, 3, activation='relu'),
        MaxPooling1D(2),
        Dropout(0.5),
        
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')  # Binary classification
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Create and compile the model
input_shape = (X_train.shape[1], 1)  # (128, 1)
model = create_1d_cnn_model(input_shape)

# Save the best model based on validation accuracy
checkpoint = ModelCheckpoint('model/parkinson_1dcnn_model.h5', monitor='val_accuracy', save_best_only=True, mode='max')

# Train the model
history = model.fit(
    X_train, y_train,
    epochs=600,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[checkpoint]
)

# Evaluate the model
val_loss, val_accuracy = model.evaluate(X_test, y_test)
print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")

print("1D CNN Model training completed and saved as 'parkinson_1dcnn_model.h5'.")

