# Maize FYP — Feature Selection on MobileNetV2 for Leaf Disease Classification

Four-class maize leaf disease classification (Gray Leaf Spot / Common Rust /
Northern Leaf Blight / Healthy) on the PlantVillage maize subset (3,852 images).

The project studies a simple question: **given the 1,280-dimensional feature
vector that MobileNetV2 extracts, how much can we compress it before
classification accuracy meaningfully drops — and does the optimal selection
strategy depend on the backbone?**

---

## Architecture

```
                          PlantVillage maize images
                          (3,852 images · 4 classes)
                                       │
               ┌───────────────────────┼───────────────────────┐
               ▼                       ▼                       ▼
        ┌─────────────┐         ┌─────────────┐         ┌─────────────┐
        │   Route FZ   │         │   Route FT   │         │   Route E2E  │
        │ Frozen ImageNet│        │ Fine-tuned   │        │ End-to-end  │
        │ MobileNetV2   │        │ MobileNetV2  │        │ MobileNetV2  │
        │ (weights frozen)│       │ (part A 70%) │        │ (full train) │
        └──────┬───────┘         └──────┬───────┘         └──────┬───────┘
               │                        │                        │
               ▼                        ▼                        ▼
          1,280 dim                 1,280 dim              softmax → 4 cls
               │                        │                        │
               └─────────────┬──────────┘                        │
                             ▼                                   │
               ┌─────────────────────────────┐                   │
               │     Feature Selection Study    │                   │
               │                               │                   │
               │   GA · Random (matched k)     │                   │
               │   ANOVA F-test (top-k)        │                   │
               │   k ∈ {32, 64, 128, 256}     │                   │
               │   × 5 seeds × 2 backbones     │                   │
               └──────────────┬──────────────┘                   │
                              ▼                                   ▼
                     StandardScaler + LinearSVC
                              │
                              ▼
                     Validation & Test metrics
```

| Route | Backbone | Feature dim | All-features test acc |
|---|---|---|---|
| **FZ** | Frozen ImageNet MobileNetV2 | 1,280 | 94.29% |
| **FT** | Fine-tuned (part A) MobileNetV2 | 1,280 | 96.89% |
| **E2E** | End-to-end fine-tuned MobileNetV2 | — (softmax) | 97.40% |

---

## Pipeline

```
Stage 1  Data preparation        dataset.py
                                    → split_manifest.csv (70 / 15 / 15)
Stage 2  Backbone training       finetune_cnn.py --mode {full | partA}
Stage 3  Feature extraction      feature_extraction.py          (FZ)
                                  extract_study_features.py     (FT)
                                    → 1,280-dim .npy for all splits
Stage 4  Feature selection       ga_feature_selection.py        (single run)
                                  ft_selection_study.py          (batch grid)
                                    → data/processed_{fz,ft}/ga_*/
Stage 5  Evaluation & figures    final_evaluation.py --test
                                  plot_confusion_matrix.py
                                    → study_{fz,ft}_{val,test}.csv
                                    → confusion_matrices.png, etc.
```

### Design choices

- **Double isolation** — the FT backbone sees only 70% of the training split
  (part A); the remaining 30% (part B) is held out for the downstream SVM.
  Test set is frozen throughout; it is only touched when a script is run
  with an explicit `--test` flag.
- **Matched-k comparison** — GA / Random / ANOVA are always evaluated at the
  same k, so performance differences reflect feature quality, not count.
- **Shared downstream classifier** — every experiment uses
  `StandardScaler + LinearSVC(C=1.0)`.

---

## Key findings (test set)

### 1. Fine-tuned features compress far better than frozen features

| Route | All 1,280 dim | Best reduced point | Test acc | Retention |
|---|---|---|---|---|
| FT | 96.89% | **GA, k ≈ 35** | 96.71 ± 0.64% | **99.8%** |
| FZ | 94.29% | **ANOVA, k ≈ 270** | 93.77 ± 0.41% | 99.4% |

FT features survive a 36× compression (1,280 → 35) with almost no loss.
Frozen features need ~4× more dimensions just to retain the same fraction
of full-feature accuracy.

### 2. No single selection strategy wins everywhere

**FT features** — random selection is already near ceiling.

At k ≈ 35: Random 96.85% ≈ GA 96.71% ≫ ANOVA 88.89%. Fine-tuning spreads
discriminative information so uniformly that picking features at random
works almost as well as GA.

**FZ features** — ANOVA wins across all target sizes.

| k | GA | Random | ANOVA |
|---|---|---|---|
| 56 | 89.7% | 85.2% | **91.0%** |
| 75 | 90.5% | 86.6% | **92.3%** |
| 157 | 89.5% | 87.5% | **92.1%** |
| 270 | 92.0% | 89.6% | **93.8%** |

GA consistently beats Random on frozen features but never catches up to
ANOVA, suggesting frozen ImageNet features have discriminative signal
localized enough for a simple F-test to pick out.

### 3. The E2E baseline reaches 97.40% test accuracy

Confusion is concentrated between Gray Leaf Spot and Northern Leaf Blight
(15 misclassified examples out of 775); Common Rust and Healthy are
classified perfectly.

---

## Directory layout

```
data/
  raw/                         PlantVillage images (4 class folders)
  processed/
    split_manifest.csv          train / val / test split table
    features/                    1,280-dim .npy (from feature_extraction.py)
    ga_*/                        per-experiment folders
                                  (selected_feature_indices.npy, summary.json, ...)
    final_eval/                  FZ route final results
      final_summary.csv          Baseline / GA / Random / ANOVA test-set metrics
      confusion_matrices.png     Baseline + median GA + ANOVA confusion matrices
      tradeoff.png               accuracy vs number of features
      convergence.png            GA convergence curves
    study_fz_{val,test}.csv      FZ cross-experiment summary — core results
    study_ft_{val,test}.csv      FT cross-experiment summary — core results

models/
  mobilenetv2_full.{pt, summary.json, history.csv}    E2E baseline (test acc 97.40%)
  mobilenetv2_partA.{pt, summary.json, history.csv}   FT backbone

src/
  dataset.py                     prepare split_manifest.csv
  finetune_cnn.py                train the two MobileNetV2 backbones
  feature_extraction.py          frozen-weight feature extraction (FZ route)
  extract_study_features.py      fine-tuned feature extraction (FT route)
  ga_feature_selection.py        single selection run (GA / Random / ANOVA)
  ft_selection_study.py          batch orchestration over k × seed × method
  final_evaluation.py            FZ final test eval + figures
```

---

## Quick commands

```bash
# Stage 1 — data split
python src/dataset.py

# Stage 2 — train the two backbones
python src/finetune_cnn.py --mode partA
python src/finetune_cnn.py --mode full --eval-test   # ⚠ touches the test set

# Stage 3 — extract 1,280-dim features
python src/feature_extraction.py                      # FZ route
python src/extract_study_features.py                  # FT route

# Stage 4 — run the full selection study on both routes
python src/ft_selection_study.py --data-root data/processed_fz --tag fz --run
python src/ft_selection_study.py --data-root data/processed_ft --tag ft --run

# Stage 5 — generate figures and final test results
python src/ft_selection_study.py --data-root data/processed_fz --tag fz --test
python src/ft_selection_study.py --data-root data/processed_ft --tag ft --test
python plot_confusion_matrix.py                       # E2E baseline matrix
```