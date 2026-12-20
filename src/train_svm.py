from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import joblib


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = PROJECT_DIR / "data" / "processed" / "features"
GA_DIR = PROJECT_DIR / "data" / "processed" / "ga"
MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """Load training and validation features and labels."""

    # All 1280 CNN features
    X_train_all = np.load(FEATURE_DIR / "train_features.npy")
    y_train = np.load(FEATURE_DIR / "train_labels.npy")

    X_val_all = np.load(FEATURE_DIR / "val_features.npy")
    y_val = np.load(FEATURE_DIR / "val_labels.npy")

    # GA-selected features
    X_train_ga = np.load(GA_DIR / "train_selected_features.npy")
    y_train_ga = np.load(GA_DIR / "train_labels.npy")

    X_val_ga = np.load(GA_DIR / "val_selected_features.npy")
    y_val_ga = np.load(GA_DIR / "val_labels.npy")

    # Check that labels match
    assert np.array_equal(y_train, y_train_ga), (
        "Training labels do not match!"
    )
    assert np.array_equal(y_val, y_val_ga), (
        "Validation labels do not match!"
    )

    return (
        X_train_all,
        y_train,
        X_val_all,
        y_val,
        X_train_ga,
        X_val_ga,
    )


def train_and_evaluate(name, X_train, y_train, X_val, y_val):
    """Train an SVM model and evaluate it on validation data."""

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("Training feature shape:", X_train.shape)
    print("Validation feature shape:", X_val.shape)

    # Scale features, then train the SVM classifier
    model = make_pipeline(
        StandardScaler(),
        LinearSVC(
            C=1.0,
            max_iter=5000,
            random_state=42,
        ),
    )

    model.fit(X_train, y_train)

    # Evaluate on validation data
    y_pred = model.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)

    print(f"\nValidation accuracy: {accuracy:.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_val,
            y_pred,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_val, y_pred))

    # Save the trained model
    model_path = MODEL_DIR / f"{name}.joblib"
    joblib.dump(model, model_path)

    print("\nModel saved to:", model_path)

    return accuracy


def main():
    (
        X_train_all,
        y_train,
        X_val_all,
        y_val,
        X_train_ga,
        X_val_ga,
    ) = load_data()

    print("Data loaded successfully.")
    print("Original feature count:", X_train_all.shape[1])
    print("GA-selected feature count:", X_train_ga.shape[1])

    # Experiment 1: CNN features + SVM
    accuracy_baseline = train_and_evaluate(
        "cnn_svm_baseline",
        X_train_all,
        y_train,
        X_val_all,
        y_val,
    )

    # Experiment 2: CNN features + GA + SVM
    accuracy_ga = train_and_evaluate(
        "cnn_ga_svm",
        X_train_ga,
        y_train,
        X_val_ga,
        y_val,
    )

    print("\n" + "=" * 60)
    print("VALIDATION COMPARISON")
    print("=" * 60)

    print(f"CNN + SVM accuracy:    {accuracy_baseline:.4f}")
    print(f"CNN + GA + SVM accuracy: {accuracy_ga:.4f}")
    print(f"Feature reduction:     {1 - X_train_ga.shape[1] / X_train_all.shape[1]:.2%}")

    print("\nTraining and validation completed.")


if __name__ == "__main__":
    main()
