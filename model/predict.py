from config import MODEL_PATH, VECTORIZER_PATH
from preprocessing.feature_extractor import extract_tfidf_features
from preprocessing.text_cleaner import clean_text
from utils.helper import load_pickle


def predict_email(text, model=None, vectorizer=None):
    """Predict whether an email is phishing or safe."""
    cleaned_text = clean_text(text)

    if model is None:
        model = load_pickle(MODEL_PATH)
    if vectorizer is None:
        vectorizer = load_pickle(VECTORIZER_PATH)

    _, features = extract_tfidf_features([cleaned_text], vectorizer=vectorizer)
    prediction = model.predict(features)[0]
    return "Phishing" if prediction == 1 else "Safe"
