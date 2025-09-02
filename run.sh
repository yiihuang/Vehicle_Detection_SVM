#!/bin/bash

# Vehicle Detection HOG-SVM Project Runner
# This script runs the vehicle detection project with proper environment setup

# Set the project root directory
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

echo "Starting Vehicle Detection HOG-SVM Project..."

# Check if virtual environment exists and activate it
if [ -d ".venv" ]; then
    echo "Activating virtual environment..."
    source .venv/bin/activate
else
    echo "Virtual environment not found. Creating a new one..."
    python3 -m venv .venv
    source .venv/bin/activate
    
    # Install requirements
    echo "Installing required packages..."
    pip install -r requirements.txt
fi

# Ensure requirements are installed
echo "Checking dependencies..."
pip install -r requirements.txt --quiet

# Run the detect script
echo "Running vehicle detection..."
python detect.py

# If running without a virtual environment, uncomment this line:
# python3 detect.py

# Deactivate the virtual environment
if [ -n "$VIRTUAL_ENV" ]; then
    deactivate
fi

echo "Vehicle detection process complete!"
