from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib

from config import MODEL_PATH, RANDOM_STATE, TEST_SIZE, VECTORIZER_PATH
from preprocessing.feature_extractor import extract_tfidf_features


def map_label(label):
    """Convert label text into numeric values for training."""
    if isinstance(label, str):
        label = label.strip().lower()
        if label in {"phishing", "spam", "1", "true"}:
            return 1
        return 0
    return int(label)


def train_model(df):
    """Train a logistic regression classifier and save the model."""
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("Dataset must contain 'text' and 'label' columns.")

    train_df = df[["text", "label"]].copy()
    train_df["text"] = train_df["text"].astype(str).str.strip()
    train_df = train_df[train_df["text"] != ""]
    train_df["label"] = train_df["label"].apply(map_label)

    X = train_df["text"].tolist()
    y = train_df["label"].tolist()

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
        )

    vectorizer, X_train_tfidf = extract_tfidf_features(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(
        max_iter=5000,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        solver="liblinear",
    )
    model.fit(X_train_tfidf, y_train)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    return model, vectorizer, X_test_tfidf, y_test
