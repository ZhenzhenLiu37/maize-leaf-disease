"""
Figures and final evaluation for the maize FYP.

Reads the experiment folders data/processed/ga_<exp>/ written by
ga_feature_selection.py.

Default run (VALIDATION ONLY, the test set is not touched):
    python src/final_evaluation.py
  -> tradeoff.png     number of features vs validation accuracy
  -> convergence.png  GA convergence curves of the exp9 seeds

Final run (reads the TEST set; do this once, after the configuration is frozen):
    python src/final_evaluation.py --test --k 397 [--time-cnn]
  Groups evaluated on the test set:
    Baseline          base0                      (all 1280 features)
    GA                exp9_s42 ... exp9_s46
    Random            exp10_k<k>_s42 ... s46
    ANOVA             exp11_k<k>
  -> final_per_run.csv, final_summary.csv, confusion_matrices.png
  --time-cnn additionally times one MobileNetV2 forward pass (CPU, random
  224x224 input, architecture only) to compare with the SVM stage.

All outputs go to data/processed/final_eval/.
"""

import argparse
import csv
import io
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser(description="Figures and final evaluation")
    p.add_argument("--data-root", type=Path, default=ROOT / "data" / "processed")
    p.add_argument("--test", action="store_true",
                   help="evaluate the final models on the TEST set (do this once)")
    p.add_argument("--k", type=int, default=397,
                   help="k used by the matched random / ANOVA controls")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--time-cnn", action="store_true",
                   help="time one MobileNetV2 forward pass (needs torchvision)")
    return p.parse_args()


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def load_class_names(feature_dir, n_classes):
    try:
        data = json.loads((feature_dir / "classes.json").read_text())
        if isinstance(data, list) and len(data) == n_classes:
            return [str(c) for c in data]
        if isinstance(data, dict):
            if all(str(k).isdigit() for k in data):
                return [str(data[str(i)]) for i in range(n_classes)]
            if all(isinstance(v, int) for v in data.values()):
                inv = {v: k for k, v in data.items()}
                return [str(inv[i]) for i in range(n_classes)]
    except Exception:
        pass
    return [f"class_{i}" for i in range(n_classes)]


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


# --------------------------------------------------
# Part 1: validation-only figures
# --------------------------------------------------

def collect_summaries(data_root):
    rows = []
    for path in sorted(data_root.glob("ga_*/summary.json")):
        s = json.loads(path.read_text())
        cfg = s["config"]
        rows.append({
            "exp": path.parent.name[len("ga_"):],
            "method": cfg["method"],
            "n_features": s["selected_feature_count"],
            "val_acc": s["validation"]["val_accuracy"] * 100,
            "class_weight": cfg.get("class_weight", "none"),
            "fitness": cfg.get("fitness", "acc"),
        })
    return rows


def plot_tradeoff(rows, out_path):
    # Only runs with the default classifier / fitness are comparable
    rows = [r for r in rows if r["class_weight"] == "none" and r["fitness"] == "acc"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    anova = sorted([r for r in rows if r["method"] == "anova"],
                   key=lambda r: r["n_features"])
    if anova:
        ax.plot([r["n_features"] for r in anova], [r["val_acc"] for r in anova],
                "s-", color="tab:green", label="ANOVA top-k (k=1280: all features)")

    groups = {}
    for r in rows:
        if r["method"] == "random":
            groups.setdefault(r["n_features"], []).append(r["val_acc"])
    if groups:
        ks = sorted(groups)
        ax.errorbar(ks, [np.mean(groups[k]) for k in ks],
                    yerr=[mean_std(groups[k])[1] for k in ks],
                    fmt="^--", color="tab:blue", capsize=3,
                    label="Random (mean ± SD, 5 seeds)")

    ga = [r for r in rows if r["method"] == "ga"]
    final_ga = [r for r in ga if r["exp"].startswith("exp9_")]
    other_ga = [r for r in ga if not r["exp"].startswith("exp9_")]
    if final_ga:
        ax.scatter([r["n_features"] for r in final_ga],
                   [r["val_acc"] for r in final_ga],
                   c="tab:red", marker="o", zorder=3,
                   label=f"GA exp9 ({len(final_ga)} seeds)")
    if other_ga:
        ax.scatter([r["n_features"] for r in other_ga],
                   [r["val_acc"] for r in other_ga],
                   c="tab:orange", marker="D", zorder=3,
                   label="GA other runs (labelled)")
        for r in other_ga:
            ax.annotate(r["exp"], (r["n_features"], r["val_acc"]),
                        textcoords="offset points", xytext=(6, -11), fontsize=7)

    ax.set_xlabel("Number of selected features")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("Feature count vs validation accuracy (validation set)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Saved", out_path)


def plot_convergence(data_root, seeds, out_path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    plotted = 0
    for s in seeds:
        log = data_root / f"ga_exp9_s{s}" / "generation_log.csv"
        if not log.exists():
            continue
        with open(log) as f:
            rows = list(csv.DictReader(f))
        ax.plot([int(r["generation"]) for r in rows],
                [float(r["best_so_far_fitness"]) for r in rows],
                marker="o", ms=3, label=f"seed {s}")
        plotted += 1
    if plotted:
        ax.set_xlabel("Generation")
        ax.set_ylabel("Best fitness so far")
        ax.set_title("GA convergence (exp9)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path, dpi=200)
        print("Saved", out_path)
    else:
        print("No exp9 generation logs found; skipped convergence plot.")
    plt.close(fig)


# --------------------------------------------------
# Part 2: final evaluation on the test set
# --------------------------------------------------

def evaluate_run(exp_dir, class_names):
    summary = json.loads((exp_dir / "summary.json").read_text())
    cfg = summary["config"]

    X_train = np.load(exp_dir / "train_selected_features.npy")
    y_train = np.load(exp_dir / "train_labels.npy")
    X_test = np.load(exp_dir / "test_selected_features.npy")
    y_test = np.load(exp_dir / "test_labels.npy")

    clf = make_pipeline(
        StandardScaler(),
        LinearSVC(C=1.0, max_iter=5000, random_state=cfg["seed"],
                  class_weight=None if cfg["class_weight"] == "none" else "balanced"),
    )

    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    train_sec = time.perf_counter() - t0

    clf.predict(X_test)  # warm-up
    times = []
    for _ in range(30):
        t0 = time.perf_counter()
        clf.predict(X_test)
        times.append(time.perf_counter() - t0)
    predict_us = float(np.median(times) / len(X_test) * 1e6)

    buffer = io.BytesIO()
    joblib.dump(clf, buffer)
    model_kb = len(buffer.getvalue()) / 1024

    y_pred = clf.predict(X_test)
    recalls = recall_score(y_test, y_pred, average=None)

    row = {
        "n_features": X_test.shape[1],
        "test_accuracy": accuracy_score(y_test, y_pred),
        "macro_precision": precision_score(y_test, y_pred, average="macro"),
        "macro_recall": recall_score(y_test, y_pred, average="macro"),
        "macro_f1": f1_score(y_test, y_pred, average="macro"),
        "svm_train_sec": train_sec,
        "svm_predict_us_per_image": predict_us,
        "model_kb": model_kb,
    }
    for name, r in zip(class_names, recalls):
        row[f"recall_{name}"] = float(r)

    return row, confusion_matrix(y_test, y_pred)


def time_cnn_forward():
    import torch
    import torchvision

    model = torchvision.models.mobilenet_v2(weights=None).features.eval()
    pool = torch.nn.AdaptiveAvgPool2d(1)
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(10):
            pool(model(x)).flatten(1)
        times = []
        for _ in range(50):
            t0 = time.perf_counter()
            pool(model(x)).flatten(1)
            times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1000)


def plot_confusions(cms, class_names, out_path):
    fig, axes = plt.subplots(1, len(cms), figsize=(4.6 * len(cms), 4.4))
    axes = np.atleast_1d(axes)
    for ax, (title, cm) in zip(axes, cms.items()):
        ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=40, ha="right", fontsize=7)
        ax.set_yticklabels(class_names, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Saved", out_path)


def final_evaluation(args, out_dir):
    feature_dir = args.data_root / "features"
    n_classes = len(np.unique(np.load(feature_dir / "test_labels.npy")))
    class_names = load_class_names(feature_dir, n_classes)

    groups = {
        "Baseline (all features)": ["base0"],
        "GA (exp9)": [f"exp9_s{s}" for s in args.seeds],
        f"Random k={args.k}": [f"exp10_k{args.k}_s{s}" for s in args.seeds],
        f"ANOVA k={args.k}": [f"exp11_k{args.k}"],
    }

    per_run, cms = [], {}
    for group, exps in groups.items():
        for exp in exps:
            exp_dir = args.data_root / f"ga_{exp}"
            if not (exp_dir / "summary.json").exists():
                print(f"WARNING: {exp_dir} not found, skipped")
                continue
            row, cm = evaluate_run(exp_dir, class_names)
            row.update({"group": group, "exp": exp})
            per_run.append(row)
            cms[exp] = cm
            print(f"{group:<26} {exp:<18} features {row['n_features']:>4}  "
                  f"acc {row['test_accuracy']:.4f}  macro-F1 {row['macro_f1']:.4f}")

    if not per_run:
        raise SystemExit("No experiments found. Run the experiments first.")

    # Per-run CSV
    fields = ["group", "exp"] + [k for k in per_run[0] if k not in ("group", "exp")]
    with open(out_dir / "final_per_run.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_run)

    # Group summary (mean ± SD)
    metric_keys = [k for k in per_run[0] if k not in ("group", "exp")]
    summary_rows = []
    for group in groups:
        runs = [r for r in per_run if r["group"] == group]
        if not runs:
            continue
        out = {"group": group, "n_runs": len(runs)}
        for key in metric_keys:
            m, s = mean_std([r[key] for r in runs])
            out[f"{key}_mean"], out[f"{key}_sd"] = m, s
        summary_rows.append(out)

    with open(out_dir / "final_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nTEST-SET SUMMARY (mean ± SD over runs)")
    print(f"{'group':<26}{'runs':>5}{'features':>10}{'accuracy %':>16}{'macro-F1':>16}"
          f"{'SVM us/img':>12}{'model KB':>10}")
    for r in summary_rows:
        print(f"{r['group']:<26}{r['n_runs']:>5}{r['n_features_mean']:>10.0f}"
              f"{r['test_accuracy_mean'] * 100:>10.2f} ± {r['test_accuracy_sd'] * 100:<4.2f}"
              f"{r['macro_f1_mean']:>10.4f} ± {r['macro_f1_sd']:<5.4f}"
              f"{r['svm_predict_us_per_image_mean']:>10.1f}{r['model_kb_mean']:>10.0f}")

    # Confusion matrices: baseline, median GA run, ANOVA
    cm_panels = {}
    if "base0" in cms:
        cm_panels["Baseline (all features)"] = cms["base0"]
    ga_runs = sorted([r for r in per_run if r["group"] == "GA (exp9)"],
                     key=lambda r: r["test_accuracy"])
    if ga_runs:
        median_run = ga_runs[len(ga_runs) // 2]
        cm_panels[f"GA, median run ({median_run['exp']})"] = cms[median_run["exp"]]
    anova_exp = f"exp11_k{args.k}"
    if anova_exp in cms:
        cm_panels[f"ANOVA k={args.k}"] = cms[anova_exp]
    plot_confusions(cm_panels, class_names, out_dir / "confusion_matrices.png")

    if args.time_cnn:
        try:
            cnn_ms = time_cnn_forward()
            svm_us = summary_rows[0]["svm_predict_us_per_image_mean"]
            print(f"\nMobileNetV2 forward pass (CPU, 1 image): {cnn_ms:.1f} ms")
            print(f"SVM prediction stage (all features):     {svm_us:.1f} us/image")
            print("Total inference time is dominated by the CNN stage.")
        except Exception as exc:
            print("CNN timing skipped:", exc)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    args = parse_args()
    out_dir = args.data_root / "final_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = collect_summaries(args.data_root)
    plot_tradeoff(rows, out_dir / "tradeoff.png")
    plot_convergence(args.data_root, args.seeds, out_dir / "convergence.png")

    if args.test:
        final_evaluation(args, out_dir)
    else:
        print("\nValidation-only run. Add --test for the final test-set evaluation.")


if __name__ == "__main__":
    main()