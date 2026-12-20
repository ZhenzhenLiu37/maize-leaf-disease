
from pathlib import Path

import numpy as np
import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


PROJECT_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = PROJECT_DIR / "data" / "processed" / "features"
GA_DIR = PROJECT_DIR / "data" / "processed" / "ga"
MODEL_DIR = PROJECT_DIR / "models"

CLASS_NAMES = [
    "Gray Leaf Spot",
    "Common Rust",
    "Northern Leaf Blight",
    "Healthy",
]


def evaluate_model(model_name, model_path, X_test, y_test):
    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    model = joblib.load(model_path)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"Test accuracy: {accuracy:.4f}")
    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1, 2, 3],
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(
        confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1, 2, 3],
        )
    )

    return accuracy


def main():
    # Test set with all 1280 CNN features
    X_test_all = np.load(FEATURE_DIR / "test_features.npy")
    y_test = np.load(FEATURE_DIR / "test_labels.npy")

    # Test set with GA-selected features
    X_test_ga = np.load(GA_DIR / "test_selected_features.npy")
    y_test_ga = np.load(GA_DIR / "test_labels.npy")

    # Ensure both test sets have identical labels
    assert np.array_equal(y_test, y_test_ga), (
        "Test labels do not match!"
    )

    print("Test data loaded successfully.")
    print("Baseline test shape:", X_test_all.shape)
    print("GA test shape:", X_test_ga.shape)
    print("Test samples:", len(y_test))

    baseline_accuracy = evaluate_model(
        "CNN + SVM",
        MODEL_DIR / "cnn_svm_baseline.joblib",
        X_test_all,
        y_test,
    )

    ga_accuracy = evaluate_model(
        "CNN + GA + SVM",
        MODEL_DIR / "cnn_ga_svm.joblib",
        X_test_ga,
        y_test,
    )

    print("\n" + "=" * 60)
    print("FINAL TEST SET COMPARISON")
    print("=" * 60)

    print(f"CNN + SVM:    {baseline_accuracy:.4f}")
    print(f"CNN + GA + SVM: {ga_accuracy:.4f}")
    print(
        "Accuracy difference (GA - baseline): "
        f"{ga_accuracy - baseline_accuracy:+.4f}"
    )

    print("\nTest evaluation completed.")


if __name__ == "__main__":
    main()
