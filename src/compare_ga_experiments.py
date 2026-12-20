from pathlib import Path

import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


# ==========================================
# Project paths
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = PROJECT_DIR / "data" / "processed" / "features"

GA_EXP1_DIR = PROJECT_DIR / "data" / "processed" / "ga_exp1"
GA_EXP2_DIR = PROJECT_DIR / "data" / "processed" / "ga_exp2"
GA_EXP3A_DIR = PROJECT_DIR / "data" / "processed" / "ga_exp3a"
GA_EXP4_DIR = PROJECT_DIR / "data" / "processed" / "ga_exp4"

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# Model training and evaluation
# ==========================================

def train_and_evaluate(
    name,
    X_train,
    y_train,
    X_val,
    y_val,
):
    """
    Train a Linear SVM model and evaluate it
    using the validation dataset.
    """

    print("\n" + "=" * 60)
    print(f"Evaluating: {name}")
    print("=" * 60)

    model = make_pipeline(
        StandardScaler(),
        LinearSVC(
            C=1.0,
            max_iter=5000,
            random_state=42,
        ),
    )

    # Train model
    model.fit(X_train, y_train)

    # Predict validation labels
    y_pred = model.predict(X_val)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_val, y_pred)

    macro_f1 = f1_score(
        y_val,
        y_pred,
        average="macro",
    )

    weighted_f1 = f1_score(
        y_val,
        y_pred,
        average="weighted",
    )

    # Print evaluation results
    print(f"\nValidation Accuracy: {accuracy:.4f}")
    print(f"Macro-F1:            {macro_f1:.4f}")
    print(f"Weighted-F1:         {weighted_f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_val,
            y_pred,
            digits=4,
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

    # Save trained model
    model_path = MODEL_DIR / f"{name}.joblib"
    joblib.dump(model, model_path)

    print(f"\nModel saved to: {model_path}")

    return {
        "name": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "num_features": X_train.shape[1],
    }


# ==========================================
# Load GA-selected feature datasets
# ==========================================

def load_ga_data(ga_dir):
    """
    Load training and validation datasets
    containing GA-selected features.
    """

    X_train = np.load(
        ga_dir / "train_selected_features.npy"
    )

    y_train = np.load(
        ga_dir / "train_labels.npy"
    )

    X_val = np.load(
        ga_dir / "val_selected_features.npy"
    )

    y_val = np.load(
        ga_dir / "val_labels.npy"
    )

    return X_train, y_train, X_val, y_val


# ==========================================
# Main
# ==========================================

def main():

    # --------------------------------------
    # 1. Load baseline features
    # --------------------------------------

    print("\nLoading baseline features...")

    X_train = np.load(
        FEATURE_DIR / "train_features.npy"
    )

    y_train = np.load(
        FEATURE_DIR / "train_labels.npy"
    )

    X_val = np.load(
        FEATURE_DIR / "val_features.npy"
    )

    y_val = np.load(
        FEATURE_DIR / "val_labels.npy"
    )

    print(f"Training features:   {X_train.shape}")
    print(f"Training labels:     {y_train.shape}")
    print(f"Validation features: {X_val.shape}")
    print(f"Validation labels:   {y_val.shape}")

    # --------------------------------------
    # 2. Evaluate baseline CNN-SVM
    # --------------------------------------

    baseline_result = train_and_evaluate(
        "cnn_svm_baseline",
        X_train,
        y_train,
        X_val,
        y_val,
    )

    # --------------------------------------
    # 3. Evaluate Experiment 1
    # --------------------------------------

    print("\nLoading Experiment 1...")

    X_train_exp1, y_train_exp1, X_val_exp1, y_val_exp1 = (
        load_ga_data(GA_EXP1_DIR)
    )

    assert np.array_equal(y_train, y_train_exp1)
    assert np.array_equal(y_val, y_val_exp1)

    exp1_result = train_and_evaluate(
        "cnn_ga_svm_exp1",
        X_train_exp1,
        y_train_exp1,
        X_val_exp1,
        y_val_exp1,
    )

    # --------------------------------------
    # 4. Evaluate Experiment 2
    # --------------------------------------

    print("\nLoading Experiment 2...")

    X_train_exp2, y_train_exp2, X_val_exp2, y_val_exp2 = (
        load_ga_data(GA_EXP2_DIR)
    )

    assert np.array_equal(y_train, y_train_exp2)
    assert np.array_equal(y_val, y_val_exp2)

    exp2_result = train_and_evaluate(
        "cnn_ga_svm_exp2",
        X_train_exp2,
        y_train_exp2,
        X_val_exp2,
        y_val_exp2,
    )

    # --------------------------------------
    # 5. Evaluate Experiment 3A
    # --------------------------------------

    print("\nLoading Experiment 3A...")

    X_train_exp3a, y_train_exp3a, X_val_exp3a, y_val_exp3a = (
        load_ga_data(GA_EXP3A_DIR)
    )

    assert np.array_equal(y_train, y_train_exp3a)
    assert np.array_equal(y_val, y_val_exp3a)

    exp3a_result = train_and_evaluate(
        "cnn_ga_svm_exp3a",
        X_train_exp3a,
        y_train_exp3a,
        X_val_exp3a,
        y_val_exp3a,
    )

    # --------------------------------------
    # 6. Evaluate Experiment 4
    # --------------------------------------

    print("\nLoading Experiment 4...")

    X_train_exp4, y_train_exp4, X_val_exp4, y_val_exp4 = (
        load_ga_data(GA_EXP4_DIR)
    )

    assert np.array_equal(y_train, y_train_exp4)
    assert np.array_equal(y_val, y_val_exp4)

    exp4_result = train_and_evaluate(
        "cnn_ga_svm_exp4",
        X_train_exp4,
        y_train_exp4,
        X_val_exp4,
        y_val_exp4,
    )

    # --------------------------------------
    # 7. Print validation comparison
    # --------------------------------------

    results = [
        baseline_result,
        exp1_result,
        exp2_result,
        exp3a_result,
        exp4_result,
    ]

    print("\n" + "=" * 85)
    print("VALIDATION PERFORMANCE COMPARISON")
    print("=" * 85)

    print(
        f"{'Model':<25}"
        f"{'Accuracy':>12}"
        f"{'Macro-F1':>12}"
        f"{'Weighted-F1':>15}"
        f"{'Features':>12}"
    )

    print("-" * 85)

    for result in results:

        print(
            f"{result['name']:<25}"
            f"{result['accuracy']:>12.4f}"
            f"{result['macro_f1']:>12.4f}"
            f"{result['weighted_f1']:>15.4f}"
            f"{result['num_features']:>12}"
        )

    # --------------------------------------
    # 8. Print feature reduction comparison
    # --------------------------------------

    original_feature_count = X_train.shape[1]

    print("\n" + "=" * 70)
    print("FEATURE REDUCTION COMPARISON")
    print("=" * 70)

    print(f"Original feature count: {original_feature_count}")

    for result in [
        exp1_result,
        exp2_result,
        exp3a_result,
        exp4_result,
    ]:

        selected_count = result["num_features"]

        reduction = (
            (original_feature_count - selected_count)
            / original_feature_count
        ) * 100

        print(
            f"{result['name']:<25}"
            f"Selected: {selected_count:>4}"
            f" | Reduction: {reduction:.2f}%"
        )


if __name__ == "__main__":
    main()