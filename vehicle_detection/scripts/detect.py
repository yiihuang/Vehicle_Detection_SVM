#!/usr/bin/env python3
"""
Vehicle Detection using HOG and SVM
Main entry point for the vehicle detection project
"""
import os
import sys

# Get project root path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import from package structure
from vehicle_detection.detection.detect_video import annotate_video

def main():
    """Main function for vehicle detection in videos"""
    # Import the shared data path utility
    from vehicle_detection.utils.settings import get_path
    
    # Define input path with shared data location fallback
    input_file = get_path('data/videos/project_video.mp4')
    # Define output path directly to project folder
    output_file = os.path.join(project_root, 'data', 'videos', 'output_video.mp4')
    
    print(f"Processing video: {input_file}")
    annotate_video(input_file, output_file)
    print(f"Finished processing. Output saved to: {output_file}")

if __name__ == '__main__':
    main()
