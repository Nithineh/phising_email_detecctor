import os
import joblib


def create_folder(path):
    """Create a folder if it does not already exist."""
    os.makedirs(path, exist_ok=True)


def save_pickle(obj, path):
    """Save an object to disk using joblib."""
    create_folder(os.path.dirname(path))
    joblib.dump(obj, path)


def load_pickle(path):
    """Load an object from disk using joblib."""
    return joblib.load(path)


def print_message(message, prefix="INFO"):
    """Print a formatted message."""
    print(f"[{prefix}] {message}")
