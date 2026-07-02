from sklearn.feature_extraction.text import TfidfVectorizer


def extract_tfidf_features(texts, vectorizer=None):
    """Create TF-IDF features from email text."""
    if vectorizer is None:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        features = vectorizer.fit_transform(texts)
    else:
        features = vectorizer.transform(texts)

    return vectorizer, features
