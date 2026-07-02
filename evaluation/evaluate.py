import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

from config import OUTPUT_FOLDER


def evaluate_model(model, vectorizer, X_test, y_test):
    """Evaluate the trained model and save evaluation outputs."""
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    cm = confusion_matrix(y_test, predictions)
    report = classification_report(
        y_test,
        predictions,
        target_names=["Safe", "Phishing"],
        zero_division=0,
    )

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xticks([0, 1], ["Safe", "Phishing"])
    plt.yticks([0, 1], ["Safe", "Phishing"])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="black")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "confusion_matrix.png"), dpi=300)
    plt.close()

    report_path = os.path.join(OUTPUT_FOLDER, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    print("\nModel Evaluation")
    print("=" * 40)
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"\nConfusion Matrix saved to: {os.path.join(OUTPUT_FOLDER, 'confusion_matrix.png')}")
    print(f"Classification report saved to: {report_path}")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }
