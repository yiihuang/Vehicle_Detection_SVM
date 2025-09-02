#!/usr/bin/env python3
"""
Compatibility script to handle loading the old model.p file
with newer scikit-learn versions.
"""
import pickle
import sys
import os
import importlib
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler

class ModelWrapper:
    def __init__(self):
        self.svc = LinearSVC()
        self.X_scaler = StandardScaler()
        
    def load_model(self, model_path):
        """Load the model and handle compatibility issues"""
        try:
            # Add path for compatibility with older pickle files
            if 'sklearn.preprocessing.data' not in sys.modules:
                sys.modules['sklearn.preprocessing.data'] = sys.modules['sklearn.preprocessing']
            
            # Add svm classes support
            if 'sklearn.svm.classes' not in sys.modules:
                sys.modules['sklearn.svm.classes'] = sys.modules['sklearn.svm']
                
            # Handle other potential compatibility issues
            if 'sklearn.externals.joblib' not in sys.modules:
                import joblib
                sys.modules['sklearn.externals.joblib'] = joblib
                
            with open(model_path, 'rb') as f:
                save_dict = pickle.load(f)
                
            print(f"Model loaded successfully from {model_path}")
            self.svc = save_dict['svc']
            self.X_scaler = save_dict['X_scaler']
            
            return save_dict
        except Exception as e:
            print(f"Error loading model: {e}")
            return None

if __name__ == "__main__":
    model = ModelWrapper()
    model_data = model.load_model('../../data/models/model.p')
    if model_data:
        print("Model keys:", model_data.keys())
        print("SVC type:", type(model.svc))
        print("X_scaler type:", type(model.X_scaler))
