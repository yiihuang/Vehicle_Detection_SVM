#!/usr/bin/env python3
"""
Vehicle Detection HOG-SVM Model Trainer

This script trains a new SVM model for vehicle detection using HOG features.
It automatically sets use_pretrained to False in settings and saves the
trained model to the correct location.
"""

import os
import sys
import glob
import pickle
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from vehicle_detection.data_processing.process_images import load_training_images

# Add project root to path for imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import project modules
from vehicle_detection.models.trainer import train
from vehicle_detection.detection.features import extract_features
from vehicle_detection.models.model_compat import ModelWrapper
from vehicle_detection.utils.settings import *


def load_images_from_directory(directory):
    """Load all images from a directory"""
    if not os.path.exists(directory):
        print(f"Warning: Directory {directory} does not exist")
        return []
        
    image_paths = glob.glob(os.path.join(directory, '*.png')) + \
                 glob.glob(os.path.join(directory, '*.jpg')) + \
                 glob.glob(os.path.join(directory, '*.jpeg'))
                 
    print(f"Found {len(image_paths)} images in {directory}")
    return image_paths


def create_sample_data(n_samples=100):
    """Create sample data for demonstration"""
    print("\nCreating sample training data for demonstration...")
    # Create random numpy arrays as sample images (8x8 grayscale images)
    cars = [np.random.randint(0, 256, (64, 64, 3)).astype(np.uint8) for _ in range(n_samples)]
    notcars = [np.random.randint(0, 256, (64, 64, 3)).astype(np.uint8) for _ in range(n_samples)]
    
    print(f"Created {len(cars)} vehicle samples and {len(notcars)} non-vehicle samples")
    return cars, notcars


def train_new_model(use_sample_data=True):
    """Train a new SVM model for vehicle detection"""
    print("Starting vehicle detection model training...\n")
    
    # Initialize classifier and scaler
    print("Initializing LinearSVC classifier and StandardScaler...")
    svc = LinearSVC()
    X_scaler = StandardScaler()
    
    # Try to load real training data from shared location or local project
    from vehicle_detection.utils.settings import get_path
    
    # Use shared paths with fallback
    vehicle_dir = get_path('data/training/vehicles')
    non_vehicle_dir = get_path('data/training/non-vehicles')
    
    # Check if training data directories exist
    has_real_data = os.path.exists(vehicle_dir) and os.path.exists(non_vehicle_dir)
    
    if has_real_data:
        print("\nLoading training data from directories:")
        # Use the new image processing function to load images properly
        cars, notcars = load_training_images(vehicle_dir, non_vehicle_dir, max_samples=1000)
        
        # If we have enough images, use them for training
        if len(cars) > 10 and len(notcars) > 10:
            print("Using real training data for model training")
            use_sample_data = False
        else:
            use_sample_data = True
    
    # If real data not available or insufficient, use sample data
    if use_sample_data:
        print("\nReal training data not found or insufficient.")
        cars, notcars = create_sample_data(n_samples=100)
        
    # Show HOG parameters that will be used
    print(f"\nModel will be trained using HOG parameters:")
    print(f" - Color space: {color_space}")
    print(f" - Orientations: {orient}")
    print(f" - Pixels per cell: {pix_per_cell}")
    print(f" - Cells per block: {cell_per_block}")
    print(f" - HOG channel: {hog_channel}")
    
    # Train the model
    print("\nTraining model... (this may take several minutes)")
    train(cars, notcars, svc, X_scaler)
    
    # The train function doesn't save the model, so we'll save it manually
    print("\nSaving model to disk...")
    try:
        # Create a model wrapper to save both SVC and scaler
        # Important: Use 'X_scaler' as the key name to match what model_compat.py expects
        model_wrapper = {}
        model_wrapper['svc'] = svc
        model_wrapper['X_scaler'] = X_scaler  # Changed from 'scaler' to 'X_scaler'
        
        # Ensure the directory exists
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # Save the model using pickle
        with open(model_path, 'wb') as file:
            pickle.dump(model_wrapper, file)
            
        print("\nModel training completed successfully!")
        print(f"Model saved to: {model_path}")
        return True
    except Exception as e:
        print(f"\nError saving model: {str(e)}")
        return False


def main():
    """Main function for training the vehicle detection model"""
    # Import the settings
    from vehicle_detection.utils.settings import get_path, _shared_data_root, _project_root
    
    # Make sure data/models directory exists in both locations
    os.makedirs(os.path.join(_project_root, 'data', 'models'), exist_ok=True)
    os.makedirs(os.path.join(_shared_data_root, 'data', 'models'), exist_ok=True) 
    
    # Create data/training directory if it doesn't exist in both locations
    for root_dir in [_project_root, _shared_data_root]:
        vehicles_dir = os.path.join(root_dir, 'data', 'training', 'vehicles')
        non_vehicles_dir = os.path.join(root_dir, 'data', 'training', 'non-vehicles')
        os.makedirs(vehicles_dir, exist_ok=True)
        os.makedirs(non_vehicles_dir, exist_ok=True)
    
    # Print instructions for adding real training data
    shared_vehicles = os.path.join(_shared_data_root, 'data', 'training', 'vehicles')
    shared_non_vehicles = os.path.join(_shared_data_root, 'data', 'training', 'non-vehicles')
    
    print("\nData locations:")
    print("==============")
    print("Shared data location (preferred):")
    print(f"  - Vehicles: {shared_vehicles}")
    print(f"  - Non-vehicles: {shared_non_vehicles}")
    print("\nLocal data location (fallback):")
    print(f"  - Vehicles: {os.path.join(_project_root, 'data', 'training', 'vehicles')}")
    print(f"  - Non-vehicles: {os.path.join(_project_root, 'data', 'training', 'non-vehicles')}")
    print("\nIf no real training data is found, sample data will be used.")
    
    # Train new model
    train_new_model()

if __name__ == "__main__":
    main()
