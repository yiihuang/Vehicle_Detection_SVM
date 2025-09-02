# 📊 Project Title: *Vehicle Detection using HOG-SVM*

## Overview

This project implements a computer vision system that can detect and track vehicles in video streams using Histogram of Oriented Gradients (HOG) features with Support Vector Machine (SVM) classifiers. It solves the problem of automated vehicle detection in dashcam footage, which is a critical component in autonomous driving systems, traffic monitoring, and driver assistance technologies.

## 🎥 Demo

![Vehicle Detection Demo](img/demo.gif)

---

## 📁 Project Structure

```
vehicle_detection_hog_svm/
│
├── shared data location:                 # Central shared data repository
│   /home/umair/shared/vehicle_detection_data/
│   └── data/
│       ├── models/                      # All trained models
│       ├── training/                    # All training data
│       │   ├── vehicles/                # Vehicle training images
│       │   └── non-vehicles/            # Non-vehicle training images
│       └── videos/                      # All video files
│           ├── project_video.mp4        # Input video
│           └── output_video.mp4         # Output video with detections
│
├── vehicle_detection/                    # Main package for vehicle detection
│   ├── __init__.py                       # Makes vehicle_detection a Python package
│   ├── detection/                        # Vehicle detection code
│   │   ├── __init__.py                   # Makes detection a Python package
│   │   ├── detect_video.py               # Main detection pipeline for video streams
│   │   ├── features.py                   # Feature extraction (HOG, color, etc.)
│   │   ├── hot_windows.py                # Tracking detection windows over time
│   │   └── windows.py                    # Sliding window implementation
│   ├── models/                           # Model training and handling
│   │   ├── __init__.py                   # Makes models a Python package
│   │   ├── model_compat.py               # Compatibility wrapper for model loading
│   │   ├── pickle_data.py                # Data serialization utilities
│   │   └── trainer.py                    # SVM model training code
│   ├── scripts/                          # Execution scripts
│   │   ├── __init__.py                   # Makes scripts a Python package
│   │   ├── detect.py                     # Detection script implementation
│   │   └── train_model.py                # Training script implementation
│   └── utils/                            # Utility functions
│       ├── __init__.py                   # Makes utils a Python package
│       └── settings.py                   # Configuration parameters with shared data handling
│
├── example_images/                       # Sample images for documentation
├── test_images/                          # Test images for detection validation
├── train.py                              # Entry point for model training
├── detect.py                             # Entry point for vehicle detection
├── requirements.txt                      # Python dependencies list
├── run.sh                                # Shell script to run the entire project
└── README.md                             # Project documentation (this file)
```

---

## 🔧 Setup and Installation Instructions

### 1. Transfer the project files to the server

Transfer the project files from your local machine to the server using scp:

```bash
# For a zipped project file
scp -i /path/to/your/private_key /path/to/vehicle_detection_hog_svm.zip username@20.83.165.39:/path/to/destination/

# If transferring a directory
scp -i /path/to/your/private_key -r /path/to/vehicle_detection_hog_svm/ username@20.83.165.39:/path/to/destination/
```

### 2. Connect to the server and unzip (if necessary)

```bash
# Connect to the server
ssh -i /path/to/your/private_key username@20.83.165.39

# Navigate to where you uploaded the files
cd /path/to/destination/

# If you uploaded a zip file, unzip it
unzip vehicle_detection_hog_svm.zip

# Navigate into the project directory
cd vehicle_detection_hog_svm
```

### 3. Connect VS Code to the SSH server

1. Install the "Remote - SSH" extension in VS Code
2. Press F1 and select "Remote-SSH: Connect to Host..."
3. Select "+ Add New SSH Host..."
4. Enter: `ssh -i /path/to/your/private_key username@20.83.165.39`
5. Select a config file to update (usually the first option)
6. Click "Connect" when VS Code asks
7. Once connected, open the project folder via "File > Open Folder"

### 4. Set up the environment
Create a virtual environment and activate it:
```bash
# Create virtual environment
python3 -m venv .venv

# Activate on Linux/Mac
source .venv/bin/activate

# Activate on Windows
# .venv\Scripts\activate
```

### 5. Install required dependencies
Install all the packages needed for the project:
```bash
pip install -r requirements.txt
```

### 6. (Optional): Use the convenience shell script
Alternatively, you can use the provided shell script that combines all the setup and execution steps in one command:

```bash
# First make the script executable
chmod +x run.sh

# Then run it
./run.sh
```

**What these commands do:**
- `chmod +x run.sh` makes the shell script executable by adding the execute permission
- `./run.sh` runs the shell script, which automates the entire workflow
---

## 💾 Shared Data Structure

This project uses a shared data directory to save disk space when multiple users are working with the same project. The shared data structure works as follows:

### Shared Data Location

All data files (models, training data, videos) are stored in a common location:
```
/home/umair/shared/vehicle_detection_data/
```

The code automatically checks this location first and falls back to local data if shared data is not available.

### How It Works

1. When loading data (models, videos, training images), the code first checks the shared location
2. If a file exists in the shared location, it's used directly (saving disk space)
3. If a file is not found in the shared location, it falls back to the local project directory
4. New trained models and generated videos are saved to both locations when possible

---

## 🛠️ Step-by-Step Guide

### Step 1: Train your own model
If you want to train your own model instead of using the pre-trained one:

```bash
# Run the training script
python train.py
```

**What this command does:**
- Loads training images from the data directory (vehicles and non-vehicles)
- Extracts HOG features from each training image with specified parameters
- May include other features like color histograms and spatial binning
- Splits the data into training and validation sets
- Creates and configures a Support Vector Machine (SVM) classifier
- Trains the SVM to distinguish between vehicle and non-vehicle images
- Evaluates the model's accuracy on the validation set
- Saves the trained model and feature extraction parameters to the data/models directory
- Updates settings to use your newly trained model in future detection runs

**For newcomers:** This step lets you create your own custom vehicle detector using machine learning. The training process teaches the computer to recognize patterns in images that correspond to vehicles versus non-vehicles. Training your own model is useful if you want to optimize for specific conditions (different lighting, vehicle types, camera angles, etc.) or experiment with different feature extraction settings.

### Step 2: Run the project
Execute the detect Python file to process the video and detect vehicles:
```bash
python detect.py
```

**What this command does:**
- Loads a pre-trained SVM model for vehicle detection
- Opens the project video file from the data directory
- Applies the HOG (Histogram of Oriented Gradients) feature extraction to each frame
- Uses a sliding window approach to search for vehicles in different regions and scales
- Implements a heatmap-based filtering system to reduce false positives
- Draws bounding boxes around detected vehicles in each frame
- Outputs an annotated video with vehicle detections highlighted
- Saves the output video to the data/videos directory as 'output_video.mp4'

**For newcomers:** This is the main entry point to run the vehicle detection algorithm. It processes each frame of the video, searching for visual patterns that match vehicle characteristics using the HOG-SVM machine learning model. The output is a video where vehicles are automatically identified with colored boxes around them.


---

## 📊 Results

The main output of this project is an annotated video file showing bounding boxes around detected vehicles. You can find the output video at:
```
data/videos/output_video.mp4
```

The annotations in the video:
- Colored bounding boxes surrounding detected vehicles
- Each bounding box indicates a high-confidence vehicle detection
- The detection pipeline uses temporal information to avoid false positives
- The vehicle detection uses HOG features which are robust to lighting variations

The SVM model's performance metrics:
- The model is trained to distinguish between vehicle and non-vehicle images
- Feature extraction uses HOG parameters defined in `src/utils/settings.py`
- The detection threshold is calibrated to balance precision and recall
