"""
Configuration file for the Phishing Email Detection project.
"""

import os

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset paths
DATASET_PATH = os.path.join(
    BASE_DIR,
    "data",
    "phishing_emails.csv"
)

SAMPLE_EMAILS_PATH = os.path.join(
    BASE_DIR,
    "data",
    "sample_emails.csv"
)

# Model path
MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "saved_model.pkl"
)

# Vectorizer path
VECTORIZER_PATH = os.path.join(
    BASE_DIR,
    "model",
    "vectorizer.pkl"
)

# Output folder
OUTPUT_FOLDER = os.path.join(
    BASE_DIR,
    "output"
)

# Train/Test Split
TEST_SIZE = 0.2

# Random seed
RANDOM_STATE = 42