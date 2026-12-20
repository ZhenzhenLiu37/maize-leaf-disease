"""
Prepare the files used by the demonstration app (demo_app.py).

The app needs three models in models/:
    mobilenetv2_full.pt        standard CNN (already created by finetune_cnn.py --mode full)
    mobilenetv2_partA.pt       fine-tuned backbone (finetune_cnn.py --mode partA)
    demo_hybrid_svm.joblib     scaler + linear SVM on a GA-selected feature subset
                               (created by this script)

The hybrid classifier is rebuilt from a finished Stage 2 experiment folder
(data/processed_ft/ga_<exp>/): the selected feature indices and the part-B
training features are read from there, and the same StandardScaler + LinearSVC
used in the experiments is fitted. By default the GA run with the highest
VALIDATION accuracy among the five seeds of the 32-feature target is used
(the test set plays no role in this choice).

Usage:
    python src/export_demo_models.py
    python src/export_demo_models.py --ga-exp ft_t32_ga_s42
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from ft_common import CLASS_NAMES, PROJECT_ROOT


def parse_args():
    p = argparse.ArgumentParser(description="Export the demo bundle")
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "processed_ft")
    p.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    p.add_argument("--tag", default="ft")
    p.add_argument("--target", type=int, default=32,
                   help="target subset size of the GA runs to choose from")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--ga-exp", default="auto",
                   help="experiment name (e.g. ft_t32_ga_s42) or 'auto'")
    return p.parse_args()


def load_summary(root, exp):
    path = root / f"ga_{exp}" / "summary.json"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run the Stage 2 study first.")
    return json.loads(path.read_text())


def choose_experiment(args):
    candidates = [f"{args.tag}_t{args.target}_ga_s{s}" for s in args.seeds]
    scored = []
    for exp in candidates:
        s = load_summary(args.data_root, exp)
        scored.append((s["validation"]["val_accuracy"],
                       -s["selected_feature_count"], exp))
    best = max(scored)  # highest validation accuracy, then fewer features
    print("Candidates (validation accuracy, features):")
    for acc, neg_k, exp in sorted(scored, reverse=True):
        print(f"  {exp:<18} {acc:.4f}  {-neg_k}")
    return best[2]


def main():
    args = parse_args()

    exp = choose_experiment(args) if args.ga_exp == "auto" else args.ga_exp
    summary = load_summary(args.data_root, exp)
    cfg = summary["config"]
    exp_dir = args.data_root / f"ga_{exp}"
    print(f"\nUsing experiment: {exp}")

    indices = np.load(exp_dir / "selected_feature_indices.npy")
    X_train = np.load(exp_dir / "train_selected_features.npy")
    y_train = np.load(exp_dir / "train_labels.npy")
    X_val = np.load(exp_dir / "val_selected_features.npy")
    y_val = np.load(exp_dir / "val_labels.npy")

    pipeline = make_pipeline(
        StandardScaler(),
        LinearSVC(C=1.0, max_iter=5000, random_state=cfg["seed"],
                  class_weight=None if cfg["class_weight"] == "none" else "balanced"),
    )
    pipeline.fit(X_train, y_train)
    val_acc = float(pipeline.score(X_val, y_val))
    logged = float(summary["validation"]["val_accuracy"])
    print(f"Selected features: {len(indices)}")
    print(f"Validation accuracy of the rebuilt classifier: {val_acc:.4f} "
          f"(experiment log: {logged:.4f})")
    if abs(val_acc - logged) > 1e-9:
        print("WARNING: the rebuilt classifier differs from the logged result.")

    args.models_dir.mkdir(exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "indices": indices,
        "class_names": CLASS_NAMES,
        "source_experiment": exp,
    }
    joblib.dump(bundle, args.models_dir / "demo_hybrid_svm.joblib")

    manifest = {
        "hybrid_source_experiment": exp,
        "hybrid_selected_features": int(len(indices)),
        "hybrid_validation_accuracy": val_acc,
        "class_names": CLASS_NAMES,
    }
    (args.models_dir / "demo_manifest.json").write_text(json.dumps(manifest, indent=2))

    for name in ["mobilenetv2_full.pt", "mobilenetv2_partA.pt"]:
        status = "found" if (args.models_dir / name).exists() else "MISSING"
        print(f"models/{name}: {status}")
    print("\nDone. Start the app with: streamlit run src/demo_app.py")


if __name__ == "__main__":
    main()
