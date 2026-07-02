import pandas as pd

from config import DATASET_PATH


def load_dataset():
    """Load and clean the phishing email dataset."""
    try:
        df = pd.read_csv(DATASET_PATH)
    except FileNotFoundError:
        print("Dataset not found!")
        raise

    if df.empty:
        raise ValueError("The dataset is empty.")

    # Standardize column names if needed
    if "Text" in df.columns and "text" not in df.columns:
        df = df.rename(columns={"Text": "text"})
    if "Label" in df.columns and "label" not in df.columns:
        df = df.rename(columns={"Label": "label"})

    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("Dataset must contain 'text' and 'label' columns.")

    df = df[["text", "label"]].copy()
    df = df.dropna()
    df = df.drop_duplicates()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df = df.reset_index(drop=True)
    return df
