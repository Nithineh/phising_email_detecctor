from preprocessing.data_loader import load_dataset
from preprocessing.text_cleaner import clean_text
from model.train_model import train_model
from evaluation.evaluate import evaluate_model
from model.predict import predict_email


def main():

    print("=" * 60)
    print("      PHISHING EMAIL DETECTION MODEL")
    print("=" * 60)

    # Load Dataset
    df = load_dataset()

    print(f"\nDataset Loaded Successfully!")
    print(f"Total Emails : {len(df)}")

    # Clean Email Text
    print("\nCleaning email text...")

    df["text"] = df["text"].apply(clean_text)

    # Train Model
    print("Training model...")

    model, vectorizer, X_test, y_test = train_model(df)

    # Evaluate Model
    print("Evaluating model...\n")

    evaluate_model(model, vectorizer, X_test, y_test)

    print("\n==============================")
    print("Test Prediction")
    print("==============================")

    email = input("\nEnter an email to classify:\n\n")

    prediction = predict_email(
        email,
        model,
        vectorizer
    )

    print("\nPrediction :", prediction)


if __name__ == "__main__":
    main()