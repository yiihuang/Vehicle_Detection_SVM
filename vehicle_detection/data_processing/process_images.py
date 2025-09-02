#!/usr/bin/env python3
"""
Image Processing Script

This script loads images from file paths and processes them for training.
It handles the conversion from file paths to image arrays that the features.py 
module expects.
"""

import os
import cv2
import numpy as np

def load_images(image_paths):
    """
    Load images from file paths and convert to a list of image arrays
    
    Args:
        image_paths: List of file paths to images
        
    Returns:
        List of image arrays (numpy arrays)
    """
    images = []
    
    print(f"Loading {len(image_paths)} images...")
    
    for path in image_paths:
        try:
            # Read the image with cv2.imread
            img = cv2.imread(path)
            
            if img is None:
                print(f"Warning: Could not read image: {path}")
                continue
                
            # Convert to RGB (since cv2.imread loads as BGR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Ensure image is 3-channel (convert grayscale to RGB if needed)
            if len(img.shape) < 3 or img.shape[2] == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                
            # Add to list
            images.append(img)
            
        except Exception as e:
            print(f"Error loading image {path}: {str(e)}")
    
    print(f"Successfully loaded {len(images)} images")
    return images


def load_training_images(vehicles_dir, non_vehicles_dir, max_samples=None):
    """
    Load vehicle and non-vehicle images from directories
    
    Args:
        vehicles_dir: Directory with vehicle image files
        non_vehicles_dir: Directory with non-vehicle image files
        max_samples: Optional limit on number of samples to load per class
        
    Returns:
        cars, notcars: Lists of image arrays
    """
    # Get all image file paths
    vehicle_paths = []
    non_vehicle_paths = []
    
    # Get vehicle images
    for ext in ['.png', '.jpg', '.jpeg']:
        vehicle_paths.extend([os.path.join(vehicles_dir, f) for f in os.listdir(vehicles_dir) 
                             if f.lower().endswith(ext)])
                             
    # Get non-vehicle images
    for ext in ['.png', '.jpg', '.jpeg']:
        non_vehicle_paths.extend([os.path.join(non_vehicles_dir, f) for f in os.listdir(non_vehicles_dir) 
                                 if f.lower().endswith(ext)])
    
    print(f"Found {len(vehicle_paths)} vehicle images and {len(non_vehicle_paths)} non-vehicle images")
    
    # Limit the number of samples if requested
    if max_samples is not None:
        if len(vehicle_paths) > max_samples:
            vehicle_paths = vehicle_paths[:max_samples]
        if len(non_vehicle_paths) > max_samples:
            non_vehicle_paths = non_vehicle_paths[:max_samples]
            
        print(f"Limited to {len(vehicle_paths)} vehicle images and {len(non_vehicle_paths)} non-vehicle images")
    
    # Load images
    cars = load_images(vehicle_paths)
    notcars = load_images(non_vehicle_paths)
    
    return cars, notcars


if __name__ == "__main__":
    # Example usage
    project_root = os.path.dirname(os.path.abspath(__file__))
    vehicles_dir = os.path.join(project_root, 'data', 'training', 'vehicles')
    non_vehicles_dir = os.path.join(project_root, 'data', 'training', 'non-vehicles')
    
    cars, notcars = load_training_images(vehicles_dir, non_vehicles_dir, max_samples=500)
    
    print(f"Loaded {len(cars)} car images and {len(notcars)} non-car images")
    
    if len(cars) > 0:
        print(f"First car image shape: {cars[0].shape}")
    if len(notcars) > 0:
        print(f"First non-car image shape: {notcars[0].shape}")
