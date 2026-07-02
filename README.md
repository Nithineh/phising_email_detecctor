# Phishing Email Detection Model

## Overview
This project trains a machine learning model to classify emails as either Phishing or Safe using a simple text classification pipeline.

## Features
- Load and clean email data
- Convert text into TF-IDF features
- Train a Logistic Regression classifier
- Evaluate the model with accuracy, precision, recall, and F1 score
- Save the trained model and vectorizer
- Predict whether a new email is phishing or safe

## Folder Structure
- data/ contains the training datasets
- preprocessing/ contains text cleaning and feature extraction logic
- model/ contains training and prediction logic
- evaluation/ contains evaluation metrics and plots
- output/ stores the confusion matrix and classification report

## Installation
Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project
From the project folder, run:

```bash
python main.py
```

## Example Output
The program will print evaluation metrics and ask for an email to classify.
