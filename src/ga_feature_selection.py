"""
Feature selection experiments for the maize FYP (MobileNetV2 features).

Every run is one numbered experiment and writes to
    data/processed/ga_<exp>/
using the same file layout as ga_exp1 ... ga_exp4:
    selected_feature_indices.npy
    train/val/test_selected_features.npy
    train/val/test_labels.npy
plus two new files:
    summary.json          (settings, feature count, validation metrics)
    generation_log.csv    (GA only: per-generation fitness, for convergence plots)

Methods (--method):
    ga      genetic algorithm (default)
    random  control: k randomly chosen features
    anova   control: top-k features by ANOVA F-test (train set only)

The test set is never used to choose features or to compute the validation
metrics; test features are only sliced with the selected indices and saved.

Examples:
    python src/ga_feature_selection.py --exp exp5 --pop 30 --gen 30 --seed 42
    python src/ga_feature_selection.py --exp exp12 --pop 20 --gen 10 --penalty 0.02 --cv-folds 3
    python src/ga_feature_selection.py --exp exp10_s42 --method random --k 370 --seed 42
    python src/ga_feature_selection.py --exp exp11 --method anova --k 370

Reproduction check: --exp exp4_check --pop 20 --gen 10 --penalty 0.02 --seed 42
should select the same features as the original ga_exp4.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------
# 1. Command-line arguments
# --------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Feature selection experiments")

    p.add_argument("--exp", required=True,
                   help="experiment label, e.g. exp5 or exp9_s42; "
                        "output goes to data/processed/ga_<exp>/")
    p.add_argument("--method", choices=["ga", "random", "anova"], default="ga")
    p.add_argument("--k", type=int, default=None,
                   help="number of features to keep (required for random / anova)")

    # GA settings
    p.add_argument("--pop", type=int, default=20, help="population size")
    p.add_argument("--gen", type=int, default=10, help="number of generations")
    p.add_argument("--crossover", type=float, default=0.8, help="crossover rate")
    p.add_argument("--mut", type=float, default=None,
                   help="per-bit mutation rate (default: 1 / number of features)")
    p.add_argument("--penalty", type=float, default=0.05,
                   help="sparsity penalty coefficient")
    p.add_argument("--min-features", type=int, default=32)
    p.add_argument("--init-density", type=float, default=0.3,
                   help="probability that a gene is 1 in the initial population")
    p.add_argument("--tournament", type=int, default=3)

    # Fitness / classifier
    p.add_argument("--cv-folds", type=int, default=1,
                   help="1 = single 80/20 internal split (original behaviour); "
                        ">1 = stratified k-fold CV on the training set for the "
                        "GA fitness (less noisy, ~k times slower)")
    p.add_argument("--fitness", choices=["acc", "macro_f1"], default="acc",
                   help="metric used inside the GA fitness function")
    p.add_argument("--class-weight", choices=["none", "balanced"], default="none",
                   help="class_weight of the LinearSVC (GA fitness and validation)")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=Path,
                   default=PROJECT_ROOT / "data" / "processed",
                   help="folder that contains features/ and the ga_exp* folders")
    p.add_argument("--overwrite", action="store_true",
                   help="allow overwriting an existing experiment folder")
    return p.parse_args()


# --------------------------------------------------
# 2. Data
# --------------------------------------------------

def load_split(feature_dir, split):
    X = np.load(feature_dir / f"{split}_features.npy")
    y = np.load(feature_dir / f"{split}_labels.npy")
    assert len(X) == len(y), f"{split}: features and labels do not match"
    return X, y


def load_class_names(feature_dir, n_classes):
    """Read features/classes.json if possible; otherwise use class indices."""
    path = feature_dir / "classes.json"
    try:
        data = json.loads(path.read_text())
        if isinstance(data, list) and len(data) == n_classes:
            return [str(c) for c in data]
        if isinstance(data, dict):
            if all(str(k).isdigit() for k in data):          # {"0": "name"}
                return [str(data[str(i)]) for i in range(n_classes)]
            if all(isinstance(v, int) for v in data.values()):  # {"name": 0}
                inv = {v: k for k, v in data.items()}
                return [str(inv[i]) for i in range(n_classes)]
    except Exception:
        pass
    return [f"class_{i}" for i in range(n_classes)]


# --------------------------------------------------
# 3. Classifier, repair, evaluation
# --------------------------------------------------

def make_classifier(args):
    class_weight = None if args.class_weight == "none" else "balanced"
    return make_pipeline(
        StandardScaler(),
        LinearSVC(C=1.0, max_iter=5000, random_state=args.seed,
                  class_weight=class_weight),
    )


def repair_chromosome(chromosome, rng, min_features):
    """1 = feature selected, 0 = not selected. Enforce a minimum count."""
    chromosome = chromosome.astype(bool, copy=True)
    selected_count = int(np.sum(chromosome))

    if selected_count < min_features:
        unselected = np.flatnonzero(~chromosome)
        chosen = rng.choice(unselected, size=min_features - selected_count,
                            replace=False)
        chromosome[chosen] = True
    return chromosome


def evaluate_chromosome(chromosome, folds, args):
    """
    fitness = mean metric over the folds - penalty * (selected / all features)
    `folds` is a list of (X_fit, y_fit, X_score, y_score); one fold = a single
    internal split, several folds = cross-validation.
    """
    metrics, accuracies = [], []
    for X_fit, y_fit, X_score, y_score in folds:
        classifier = make_classifier(args)
        classifier.fit(X_fit[:, chromosome], y_fit)
        predictions = classifier.predict(X_score[:, chromosome])

        accuracy = accuracy_score(y_score, predictions)
        accuracies.append(accuracy)
        metrics.append(f1_score(y_score, predictions, average="macro")
                       if args.fitness == "macro_f1" else accuracy)

    feature_ratio = int(np.sum(chromosome)) / len(chromosome)
    fitness = float(np.mean(metrics)) - args.penalty * feature_ratio
    return fitness, float(np.mean(accuracies))


# --------------------------------------------------
# 4. GA operators
# --------------------------------------------------

def tournament_selection(population, fitnesses, rng, tournament_size):
    candidates = rng.choice(len(population), size=tournament_size, replace=False)
    winner = candidates[np.argmax(fitnesses[candidates])]
    return population[winner].copy()


def crossover(parent1, parent2, rng, crossover_rate):
    if rng.random() < crossover_rate:
        choose_parent1 = rng.random(len(parent1)) < 0.5  # uniform crossover
        return (np.where(choose_parent1, parent1, parent2),
                np.where(choose_parent1, parent2, parent1))
    return parent1.copy(), parent2.copy()


def mutate(chromosome, rng, mutation_rate, min_features):
    chromosome = chromosome.copy()
    mask = rng.random(len(chromosome)) < mutation_rate
    chromosome[mask] = ~chromosome[mask]
    return repair_chromosome(chromosome, rng, min_features)


# --------------------------------------------------
# 5. Selection methods
# --------------------------------------------------

def run_genetic_algorithm(X_train, y_train, args, mutation_rate):
    rng = np.random.default_rng(args.seed)
    n_features = X_train.shape[1]

    # Internal splits of the training set only (val/test are never used)
    if args.cv_folds > 1:
        skf = StratifiedKFold(n_splits=args.cv_folds, shuffle=True,
                              random_state=args.seed)
        splits = list(skf.split(X_train, y_train))
    else:
        fit_idx, score_idx = train_test_split(
            np.arange(len(y_train)), test_size=0.2,
            random_state=args.seed, stratify=y_train,
        )
        splits = [(fit_idx, score_idx)]

    folds = [(X_train[a], y_train[a], X_train[b], y_train[b]) for a, b in splits]

    print(f"\nFitness evaluation: {len(folds)} fold(s) "
          f"(fit {len(splits[0][0])}, score {len(splits[0][1])} samples each), "
          f"features {n_features}")

    population = [
        repair_chromosome(rng.random(n_features) < args.init_density, rng,
                          args.min_features)
        for _ in range(args.pop)
    ]

    best_chromosome, best_fitness, best_accuracy = None, -np.inf, 0.0
    cache, stats = {}, {"evaluations": 0, "cache_hits": 0}

    def get_fitness(chromosome):
        key = chromosome.tobytes()
        if key not in cache:
            cache[key] = evaluate_chromosome(chromosome, folds, args)
            stats["evaluations"] += 1
        else:
            stats["cache_hits"] += 1
        return cache[key]

    history, start = [], time.time()

    for generation in range(args.gen):
        fitnesses, accuracies = [], []
        for chromosome in population:
            fitness, accuracy = get_fitness(chromosome)
            fitnesses.append(fitness)
            accuracies.append(accuracy)
            if fitness > best_fitness:
                best_fitness, best_accuracy = fitness, accuracy
                best_chromosome = chromosome.copy()

        fitnesses, accuracies = np.array(fitnesses), np.array(accuracies)
        counts = np.array([int(c.sum()) for c in population])

        history.append({
            "generation": generation + 1,
            "gen_best_fitness": round(float(fitnesses.max()), 6),
            "gen_mean_fitness": round(float(fitnesses.mean()), 6),
            "gen_best_accuracy": round(float(accuracies.max()), 6),
            "gen_mean_feature_count": round(float(counts.mean()), 1),
            "best_so_far_fitness": round(float(best_fitness), 6),
            "best_so_far_accuracy": round(float(best_accuracy), 6),
            "best_so_far_feature_count": int(best_chromosome.sum()),
            "elapsed_sec": round(time.time() - start, 1),
        })
        print(f"Gen {generation + 1:>3}/{args.gen} | best {fitnesses.max():.4f} | "
              f"mean {fitnesses.mean():.4f} | best-so-far {best_fitness:.4f} "
              f"({int(best_chromosome.sum())} features) | "
              f"{time.time() - start:.0f}s")

        # Elitism
        new_population = [population[int(np.argmax(fitnesses))].copy()]
        while len(new_population) < args.pop:
            p1 = tournament_selection(population, fitnesses, rng, args.tournament)
            p2 = tournament_selection(population, fitnesses, rng, args.tournament)
            c1, c2 = crossover(p1, p2, rng, args.crossover)
            c1 = mutate(c1, rng, mutation_rate, args.min_features)
            c2 = mutate(c2, rng, mutation_rate, args.min_features)
            new_population.append(c1)
            if len(new_population) < args.pop:
                new_population.append(c2)
        population = new_population

    stats.update({
        "total_sec": round(time.time() - start, 1),
        "best_internal_fitness": float(best_fitness),
        "best_internal_accuracy": float(best_accuracy),
    })
    print(f"\nGA done: {int(best_chromosome.sum())}/{n_features} features, "
          f"internal fitness {best_fitness:.4f}, internal acc {best_accuracy:.4f}, "
          f"{stats['evaluations']} evaluations, {stats['total_sec']} s")

    return np.flatnonzero(best_chromosome), history, stats


def select_random(n_features, k, seed):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_features, size=k, replace=False))


def select_anova(X_train, y_train, k):
    selector = SelectKBest(f_classif, k=k).fit(X_train, y_train)
    return selector.get_support(indices=True)


# --------------------------------------------------
# 6. Validation and saving
# --------------------------------------------------

def validate_selection(selected, X_train, y_train, X_val, y_val, class_names, args):
    classifier = make_classifier(args)
    classifier.fit(X_train[:, selected], y_train)
    predictions = classifier.predict(X_val[:, selected])

    recalls = recall_score(y_val, predictions, average=None)
    return {
        "val_accuracy": float(accuracy_score(y_val, predictions)),
        "val_macro_f1": float(f1_score(y_val, predictions, average="macro")),
        "val_weighted_f1": float(f1_score(y_val, predictions, average="weighted")),
        "val_per_class_recall": {n: float(r) for n, r in zip(class_names, recalls)},
    }


def save_experiment(out_dir, selected, splits, history, summary):
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "selected_feature_indices.npy", selected)
    for name, (X, y) in splits.items():
        np.save(out_dir / f"{name}_selected_features.npy", X[:, selected])
        np.save(out_dir / f"{name}_labels.npy", y)

    if history:
        with open(out_dir / "generation_log.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved to:", out_dir)


# --------------------------------------------------
# 7. Main
# --------------------------------------------------

def main():
    args = parse_args()

    feature_dir = args.data_root / "features"
    out_dir = args.data_root / f"ga_{args.exp}"

    # Protect existing experiments (ga_exp1 ... ga_exp4 etc.)
    if (out_dir / "selected_feature_indices.npy").exists() and not args.overwrite:
        raise SystemExit(f"{out_dir} already contains results. "
                         f"Choose a new --exp label or add --overwrite.")

    if args.method in ("random", "anova") and not args.k:
        raise SystemExit("--k is required for --method random / anova")

    X_train, y_train = load_split(feature_dir, "train")
    X_val, y_val = load_split(feature_dir, "val")
    X_test, y_test = load_split(feature_dir, "test")
    assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1]

    n_features = X_train.shape[1]
    class_names = load_class_names(feature_dir, len(np.unique(y_train)))
    mutation_rate = args.mut if args.mut is not None else 1.0 / n_features

    print(f"Experiment: {args.exp} | method: {args.method} | seed: {args.seed}")
    print(f"Train {X_train.shape} | Val {X_val.shape} | Test {X_test.shape}")

    history, ga_stats = None, None
    if args.method == "ga":
        print(f"Mutation rate: {mutation_rate}")
        selected, history, ga_stats = run_genetic_algorithm(
            X_train, y_train, args, mutation_rate)
    elif args.method == "random":
        selected = select_random(n_features, args.k, args.seed)
    else:
        selected = select_anova(X_train, y_train, args.k)

    val_metrics = validate_selection(selected, X_train, y_train, X_val, y_val,
                                     class_names, args)
    print(f"\nValidation with {len(selected)} features:")
    print(f"  accuracy {val_metrics['val_accuracy']:.4f} | "
          f"macro-F1 {val_metrics['val_macro_f1']:.4f}")
    for name, recall in val_metrics["val_per_class_recall"].items():
        print(f"  recall {name}: {recall:.4f}")

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config["mutation_rate_used"] = mutation_rate
    summary = {
        "config": config,
        "original_feature_count": n_features,
        "selected_feature_count": int(len(selected)),
        "selected_feature_ratio": len(selected) / n_features,
        "ga_stats": ga_stats,
        "validation": val_metrics,
    }

    save_experiment(
        out_dir, selected,
        {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)},
        history, summary,
    )


if __name__ == "__main__":
    main()