"""
Selection study: GA vs random vs ANOVA at several fixed subset sizes.

The grid is fixed in advance (targets x seeds). For every target size and seed:
  1. a GA run (initial density = target / 1280, fitness = 3-fold CV accuracy on
     the training set) -> it ends with some number of features k,
  2. a random subset of the same k (same seed),
  3. the ANOVA top-k subset (same k).
So the three methods are always compared at identical k.
Also an "all features" reference (SVM on all 1280 features).

Use it on both feature sets (same protocol, same images):
    --data-root data/processed_fz --tag fz     frozen ImageNet features
    --data-root data/processed_ft --tag ft     fine-tuned features

Steps:
    python src/ft_selection_study.py --data-root data/processed_ft --tag ft --run
    python src/ft_selection_study.py --data-root data/processed_ft --tag ft
    python src/ft_selection_study.py --data-root data/processed_ft --tag ft --test

--run     execute the experiments (finished ones are skipped)
(default) validation-set report, the test set is not touched
--test    adds the TEST-set results (do this once the grid is complete)

Experiment folders are written by ga_feature_selection.py as
<data-root>/ga_<tag>_t<target>_{ga,rnd,anv}_s<seed>/
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_ind

from final_evaluation import evaluate_run, load_class_names, mean_std

SRC_DIR = Path(__file__).resolve().parent
GA_SCRIPT = SRC_DIR / "ga_feature_selection.py"

METHODS = [("ga", "GA"), ("rnd", "Random (matched k)"), ("anv", "ANOVA (matched k)")]


def parse_args():
    p = argparse.ArgumentParser(description="Selection study")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--tag", required=True, help="short name, e.g. ft or fz")
    p.add_argument("--targets", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--pop", type=int, default=30)
    p.add_argument("--gen", type=int, default=30)
    p.add_argument("--penalty", type=float, default=0.02)
    p.add_argument("--cv-folds", type=int, default=3)
    p.add_argument("--run", action="store_true", help="execute the experiments")
    p.add_argument("--test", action="store_true",
                   help="include TEST-set results (do this once)")
    return p.parse_args()


# --------------------------------------------------
# Experiment names and helpers
# --------------------------------------------------

def name(tag, target, method, seed):
    return f"{tag}_t{target}_{method}_s{seed}"


def exp_dir(root, exp):
    return root / f"ga_{exp}"


def is_done(root, exp):
    return (exp_dir(root, exp) / "selected_feature_indices.npy").exists()


def load_summary(root, exp):
    path = exp_dir(root, exp) / "summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def run_selection(root, exp, extra):
    cmd = [sys.executable, str(GA_SCRIPT), "--data-root", str(root),
           "--exp", exp] + [str(x) for x in extra]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-1500:])
        print(result.stderr[-1500:])
        raise SystemExit(f"Run failed: {exp}")
    s = load_summary(root, exp)
    print(f"  {exp:<26} k={s['selected_feature_count']:>4}  "
          f"val acc {s['validation']['val_accuracy']:.4f}  "
          f"macro-F1 {s['validation']['val_macro_f1']:.4f}", flush=True)
    return s


# --------------------------------------------------
# Run the experiments
# --------------------------------------------------

def run_experiments(args):
    root = args.data_root
    n_features = np.load(root / "features" / "train_features.npy",
                         mmap_mode="r").shape[1]

    ref = f"{args.tag}_all"
    if not is_done(root, ref):
        print("Reference: all features")
        run_selection(root, ref, ["--method", "anova", "--k", n_features])

    for target in args.targets:
        print(f"\n=== target size {target} ===")
        for seed in args.seeds:
            ga_exp = name(args.tag, target, "ga", seed)
            if not is_done(root, ga_exp):
                run_selection(root, ga_exp, [
                    "--method", "ga", "--pop", args.pop, "--gen", args.gen,
                    "--penalty", args.penalty, "--cv-folds", args.cv_folds,
                    "--init-density", f"{target / n_features:.5f}",
                    "--min-features", max(4, target // 4), "--seed", seed,
                ])
            k = load_summary(root, ga_exp)["selected_feature_count"]

            rnd_exp = name(args.tag, target, "rnd", seed)
            if not is_done(root, rnd_exp):
                run_selection(root, rnd_exp, ["--method", "random", "--k", k,
                                              "--seed", seed])
            anv_exp = name(args.tag, target, "anv", seed)
            if not is_done(root, anv_exp):
                run_selection(root, anv_exp, ["--method", "anova", "--k", k,
                                              "--seed", seed])
    print("\nAll experiments finished.")


# --------------------------------------------------
# Report
# --------------------------------------------------

def collect(args, exps, class_names):
    recs = []
    for exp in exps:
        s = load_summary(args.data_root, exp)
        if s is None:
            continue
        rec = {"k": s["selected_feature_count"],
               "val_acc": s["validation"]["val_accuracy"] * 100,
               "val_f1": s["validation"]["val_macro_f1"]}
        if args.test:
            row, _ = evaluate_run(exp_dir(args.data_root, exp), class_names)
            rec["test_acc"] = row["test_accuracy"] * 100
            rec["test_f1"] = row["macro_f1"]
        recs.append(rec)
    return recs


def fmt(values, nd=2):
    m, s = mean_std(values)
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def welch_p(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(ttest_ind(a, b, equal_var=False).pvalue)


def report(args):
    root = args.data_root
    n_classes = len(np.unique(np.load(root / "features" / "test_labels.npy")))
    class_names = load_class_names(root / "features", n_classes)
    key = "test_acc" if args.test else "val_acc"
    split_name = "TEST" if args.test else "validation"

    base = collect(args, [f"{args.tag}_all"], class_names)
    table, csv_rows = {}, []

    header = f"{'target':>6} {'method':<20}{'runs':>5}{'k':>10}{'val acc %':>16}{'val F1':>16}"
    if args.test:
        header += f"{'test acc %':>16}{'test F1':>16}"
    print(f"\nSelection study '{args.tag}' ({split_name} results shown; mean ± SD over seeds)")
    print(header)

    if base:
        b = base[0]
        line = (f"{'all':>6} {'All features':<20}{1:>5}{b['k']:>10}"
                f"{b['val_acc']:>16.2f}{b['val_f1']:>16.4f}")
        if args.test:
            line += f"{b['test_acc']:>16.2f}{b['test_f1']:>16.4f}"
        print(line)

    for target in args.targets:
        for code, label in METHODS:
            exps = [name(args.tag, target, code, s) for s in args.seeds]
            recs = collect(args, exps, class_names)
            table[(target, code)] = recs
            if not recs:
                continue
            line = (f"{target:>6} {label:<20}{len(recs):>5}"
                    f"{np.mean([r['k'] for r in recs]):>10.0f}"
                    f"{fmt([r['val_acc'] for r in recs]):>16}"
                    f"{fmt([r['val_f1'] for r in recs], 4):>16}")
            row = {"target": target, "method": label, "runs": len(recs),
                   "k_mean": np.mean([r["k"] for r in recs])}
            for m in ("val_acc", "val_f1") + (("test_acc", "test_f1") if args.test else ()):
                mean, sd = mean_std([r[m] for r in recs])
                row[f"{m}_mean"], row[f"{m}_sd"] = mean, sd
            if args.test:
                line += (f"{fmt([r['test_acc'] for r in recs]):>16}"
                         f"{fmt([r['test_f1'] for r in recs], 4):>16}")
            print(line)
            csv_rows.append(row)
        print()

    print(f"Welch t-test p-values on {split_name} accuracy (GA vs other, per target; "
          "exploratory, n=5 per group):")
    for target in args.targets:
        ga = [r[key] for r in table.get((target, "ga"), [])]
        rnd = [r[key] for r in table.get((target, "rnd"), [])]
        anv = [r[key] for r in table.get((target, "anv"), [])]
        print(f"  target {target:>4}: GA vs random p = {welch_p(ga, rnd):.3f} | "
              f"GA vs ANOVA p = {welch_p(ga, anv):.3f}")

    # CSV
    suffix = "test" if args.test else "val"
    out_csv = root / f"study_{args.tag}_{suffix}.csv"
    if csv_rows:
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print("\nSaved", out_csv)

    # Plot
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    styles = {"ga": ("o-", "tab:red"), "rnd": ("^--", "tab:blue"), "anv": ("s-", "tab:green")}
    for code, label in METHODS:
        xs, ys, es = [], [], []
        for target in args.targets:
            recs = table.get((target, code), [])
            if recs:
                xs.append(np.mean([r["k"] for r in recs]))
                m, s = mean_std([r[key] for r in recs])
                ys.append(m)
                es.append(s)
        if xs:
            fmt_, color = styles[code]
            ax.errorbar(xs, ys, yerr=es, fmt=fmt_, color=color, capsize=3, label=label)
    if base:
        ax.axhline(base[0][key], color="gray", ls=":", label="All features")
    ax.set_xlabel("Number of selected features")
    ax.set_ylabel(f"{split_name.capitalize()} accuracy (%)")
    ax.set_title(f"Selection study ({args.tag}, {split_name} set; mean ± SD over seeds)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out_png = root / f"study_{args.tag}_{suffix}.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print("Saved", out_png)


def main():
    args = parse_args()
    if args.run:
        run_experiments(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
