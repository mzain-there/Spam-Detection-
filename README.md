# Spam Detection System

A lightweight spam detection application combining a trained machine learning model with targeted rule-based heuristics. This project is designed for fast local deployment, easy retraining, and simple API-driven message classification.

## Problem Statement

Unsolicited and malicious messages are a growing risk for users and systems. This project addresses the need to automatically identify spam content in short text messages by detecting both obvious keyword signals and patterns commonly used in phishing, scam, or promotional spam.

## How It Solves the Problem

- `spam_detection.py` trains a Logistic Regression classifier on a labeled SMS dataset.
- Text is normalized and vectorized using TF-IDF feature extraction to capture relevant tokens and phrases.
- The Flask backend in `app.py` loads the trained model and combines its prediction with a custom rule-based spam scoring function.
- The frontend in `frontend.html` provides a clean interface for users to submit text and receive real-time spam classification results.

## Tech Stack

- Python 3
- Flask
- Flask-CORS
- scikit-learn
- pandas
- numpy
- HTML/CSS/JavaScript for frontend

## Features

- Hybrid spam detection using both ML prediction and rule-based scoring
- REST API for easy integration
- Local UI for testing and demonstration
- Trains on the `spam.csv` dataset
- Outputs spam probability, final label, and heuristic spam score

## Installation

1. Create and activate a virtual environment.

```cmd
python -m venv spam_detection_env
spam_detection_env\Scripts\activate
```

2. Install required dependencies.

```cmd
pip install -r requirements.txt
```

## Usage

### Train the model

Run the training script to create `spam_model.pkl` from `spam.csv`.

```cmd
python spam_detection.py
```

### Start the API server

Run the Flask backend.

```cmd
python app.py
```

### Open the frontend

Open `frontend.html` in your browser and use the text input to analyze messages.

## API Endpoints

- `GET /` — health check, returns API active status
- `POST /predict` — classify text payload as spam or not spam

### Example request

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Congratulations! You won a prize."}'
```

### Example response

```json
{
  "prediction": "spam",
  "is_spam": true,
  "confidence": 0.87,
  "spam_score": 6
}
```

## Project Files

- `spam_detection.py` — model training, preprocessing, evaluation, and serialization
- `app.py` — Flask REST API that loads the trained model and applies spam scoring
- `frontend.html` — browser interface for submitting text and viewing results
- `spam.csv` — training dataset used for model development
- `spam_model.pkl` — serialized model file generated after training
- `requirements.txt` — Python dependency list

## Notes

- The model combines data-driven predictions with rule-based heuristics to improve recall on suspicious text patterns.
- If you update `spam.csv`, retrain the model by running `python spam_detection.py` again.
- Adjust the API URL in `frontend.html` if the backend is hosted on a different address or port.
