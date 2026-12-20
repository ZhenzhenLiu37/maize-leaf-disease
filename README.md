# Maize FYP: Feature Selection on MobileNetV2 for Leaf Disease Classification

Four-class maize leaf disease classification (Gray Leaf Spot / Common Rust /
Northern Leaf Blight / Healthy) on the PlantVillage maize subset (3,852 images).

The project asks whether a genetic algorithm (GA) improves CNN features for this
task, or whether simpler ways of reducing the 1,280-dimensional MobileNetV2
feature vector work equally well, and how the answer depends on the backbone:

- **RQ1** Does a GA-selected subset keep the accuracy of the full feature vector?
- **RQ2** Does the GA beat random and ANOVA subsets of the same size?
- **RQ3** Does the answer depend on whether the CNN is fine-tuned?
- **RQ4** How does the hybrid pipeline compare with an end-to-end CNN?

The full write-up is in the thesis: *A Hybrid Maize Leaf Disease Detection System
Integrating CNN and Genetic Algorithm* [add repository / thesis link].

---

## Two studies

| | Stage 1 | Stage 2 |
|---|---|---|
| Features | Frozen ImageNet MobileNetV2 | Frozen **and** fine-tuned MobileNetV2 |
| Training images for selection and SVM | 2,696 (whole training split) | 809 (part B of the training split) |
| Subset sizes | about 397 features | targets 32, 64, 128, 256 |
| Methods | GA, random, ANOVA at the same k | GA, random, ANOVA at the same k |
| Seeds | 42–46 | 42–46 |

(The thesis calls these Stage 1 and Stage 2; the numbered steps in the pipeline
below are a different thing.)

## Architecture

```
                     PlantVillage maize images (3,852, 4 classes)
                                       |
              +------------------------+------------------------+
              v                        v                        v
      Frozen ImageNet           Fine-tuned on part A       End-to-end fine-tuned
      MobileNetV2 (FZ)          (70% of train) (FT)        on full train (E2E)
              |                        |                        |
          1,280-d                  1,280-d                 softmax, 4 classes
              |                        |                        |
              +-----------+------------+                        |
                          v                                     |
              Feature selection study                           |
              GA | random (same k) | ANOVA top-k                |
              + all-features reference                          |
                          |                                     |
                          v                                     v
              StandardScaler + LinearSVC (C = 1)        Validation and test metrics
                          |
                          v
              Validation and test metrics
```

| Route | Backbone | All-features test accuracy |
|---|---|---|
| FZ (Stage 2 protocol, 809 training images) | Frozen ImageNet MobileNetV2 | 94.12% |
| FZ (Stage 1 protocol, 2,696 training images) | Frozen ImageNet MobileNetV2 | 94.29% |
| FT (Stage 2 protocol) | Fine-tuned on part A | 96.89% |
| E2E | End-to-end fine-tuned, softmax | 97.40% |

Compare FZ and FT only within the same protocol (the first and third rows).

### Design choices

- **Backbone isolation.** The FT backbone is fine-tuned on part A (70% of the
  training split) only. Part B (30%) is used for feature selection and the SVM, so
  the backbone has never seen those images.
- **No test-set leakage.** The GA fitness is computed on training data only (an
  80/20 hold-out in Stage 1, 3-fold cross-validation in Stage 2). The test set is
  read only by scripts run with an explicit `--test` or `--eval-test` flag.
- **Matched k.** GA, random and ANOVA subsets always have the same size, so
  differences reflect the selection strategy and not the number of features.
- **One classifier.** Every experiment uses `StandardScaler + LinearSVC(C=1.0)`.

---

## Key results (test set, mean ± SD over 5 seeds)

### Stage 2, fine-tuned features (all 1,280 features: 96.89%)

| Mean k | GA | Random | ANOVA |
|---|---|---|---|
| 35 | 96.71 ± 0.64 | 96.85 ± 0.63 | 88.89 ± 3.99 |
| 53 | 96.23 ± 1.22 | 96.51 ± 0.64 | 96.12 ± 0.54 |
| 139 | 96.12 ± 0.81 | 95.33 ± 0.37 | 96.54 ± 0.50 |
| 259 | 95.92 ± 1.06 | 95.12 ± 0.66 | 95.99 ± 0.14 |

### Stage 2, frozen features (all 1,280 features: 94.12%)

| Mean k | GA | Random | ANOVA |
|---|---|---|---|
| 56 | 89.72 ± 0.98 | 85.16 ± 1.74 | 90.97 ± 0.62 |
| 75 | 90.52 ± 1.27 | 86.61 ± 1.04 | 92.28 ± 0.79 |
| 157 | 89.48 ± 0.33 | 87.54 ± 1.47 | 92.08 ± 0.64 |
| 270 | 91.97 ± 0.34 | 89.58 ± 1.09 | 93.77 ± 0.41 |

### Stage 1, frozen features, about 397 selected features (all features: 94.29%)

| GA (5 seeds) | Random (5 seeds) | ANOVA |
|---|---|---|
| 91.70 ± 0.87 | 91.35 ± 0.67 | 91.70 |

### What the numbers show

1. **Fine-tuning is the largest effect.** Under the same protocol it raises the
   all-feature accuracy from 94.12% to 96.89% (+2.8 points); the end-to-end CNN
   reaches 97.40% (macro-F1 0.9635).
2. **Fine-tuned features compress strongly.** With about 35 of 1,280 features
   (2.7%), GA reaches 96.71% and random 96.85%, which is about 99.8% of the
   full-feature accuracy. Frozen features need roughly 270 features (ANOVA, 93.77%,
   about 99.6% of 94.12%), which is about 8 times more.
3. **No selection strategy wins everywhere.**
   - Fine-tuned features: GA and random cannot be separated (Welch p = 0.10 to
     0.74). ANOVA fails at the smallest size (in the one run examined, Gray Leaf
     Spot recall was 6.5% while the other classes reached 100%).
   - Frozen features: GA beats random by 1.9 to 4.6 points, but ANOVA beats GA by
     1.3 to 2.6 points.
   - Stage 1: GA, random and ANOVA are equal within noise.
4. **Efficiency.** One CNN forward pass takes about 25.5 ms per image on the CPU
   and dominates the latency; the SVM stage takes microseconds. Feature selection
   shrinks the classifier (71 KB to 23 KB at about 400 features) but not the
   end-to-end latency.
5. **Errors.** The end-to-end CNN makes 15 errors on the 578 test images, all
   between Gray Leaf Spot and Northern Leaf Blight; Common Rust and Healthy are
   classified perfectly.

Possible explanations (for example, redundancy of fine-tuned features, or why
ANOVA fails at very small k) are discussed in the thesis as hypotheses; they were
not tested directly. p-values are uncorrected and exploratory (five seeds per group).

### Limitations

Laboratory images only (the class backgrounds of the PlantVillage maize subset
may act as cues), one dataset and one data split, one architecture, a linear SVM
with fixed C (the GA selects features only), a small GA budget, and five seeds.

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/check_environment.py
```

Put the PlantVillage maize images in `data/raw/` with these four folders (the
names expected by `src/dataset.py`):

```
Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot
Corn_(maize)___Common_rust_
Corn_(maize)___Northern_Leaf_Blight
Corn_(maize)___healthy
```

Training and feature extraction used an Apple-silicon GPU (MPS); the code falls
back to CUDA or the CPU.

## Pipeline

```
Step 1  Data split          dataset.py
                              -> data/processed/split_manifest.csv (70 / 15 / 15)
Step 2  Backbones           finetune_cnn.py --mode partA | full
                              -> models/mobilenetv2_{partA,full}.pt
Step 3  Features            feature_extraction.py        (frozen, Stage 1)
                            extract_study_features.py    (frozen and fine-tuned, part B)
Step 4  Feature selection   ga_feature_selection.py      (one GA / random / ANOVA run)
                            ft_selection_study.py        (grid: k x seeds x methods)
Step 5  Evaluation          final_evaluation.py          (Stage 1 figures and test results)
                            ft_selection_study.py --test (Stage 2 test results)
                            plot_confusion_matrix.py     (end-to-end CNN)
```

## Quick commands

All commands run from the project root.

```bash
# Step 1: data split
python src/dataset.py

# Step 2: backbones (--eval-test reads the test set; run it once)
python src/finetune_cnn.py --mode partA --epochs 15
python src/finetune_cnn.py --mode full --epochs 15 --eval-test

# Step 3: features
python src/feature_extraction.py          # frozen, whole training split (Stage 1)
python src/extract_study_features.py      # Stage 2 feature sets (frozen and fine-tuned)

# Step 4 and 5, Stage 1: GA, controls, final evaluation (k = 397)
for s in 42 43 44 45 46; do
  python src/ga_feature_selection.py --exp exp9_s$s --pop 20 --gen 10 --penalty 0.02 --seed $s
  python src/ga_feature_selection.py --exp exp10_k397_s$s --method random --k 397 --seed $s
done
python src/ga_feature_selection.py --exp exp11_k397 --method anova --k 397
python src/ga_feature_selection.py --exp base0 --method anova --k 1280
python src/final_evaluation.py                 # validation figures only
python src/final_evaluation.py --test --k 397 --time-cnn

# Step 4 and 5, Stage 2: the grid on both feature sets
python src/ft_selection_study.py --data-root data/processed_fz --tag fz --run
python src/ft_selection_study.py --data-root data/processed_ft --tag ft --run
python src/ft_selection_study.py --data-root data/processed_fz --tag fz          # validation report
python src/ft_selection_study.py --data-root data/processed_ft --tag ft
python src/ft_selection_study.py --data-root data/processed_fz --tag fz --test   # test report
python src/ft_selection_study.py --data-root data/processed_ft --tag ft --test

# Figure for the end-to-end CNN
python src/plot_confusion_matrix.py
```

Seeds are fixed (42 to 46). A GA run is deterministic for a given seed; fine-tuning
on MPS may differ slightly between runs.

## Demonstration app (local)

```bash
python src/export_demo_models.py     # rebuilds the hybrid classifier from a Stage 2 GA run
streamlit run src/demo_app.py
```

The app classifies an uploaded photo, a camera image or a random test image with
the end-to-end CNN, the hybrid pipeline (fine-tuned backbone, GA subset, linear
SVM) or both, and shows a Grad-CAM heat map. Images are processed locally and are
not stored. It is a research prototype trained on laboratory images and is not a
substitute for a plant-health expert.

---

## Directory layout

```
README.md
requirements.txt

src/
  dataset.py                  create split_manifest.csv
  ft_common.py                shared helpers, part A / part B partition
  finetune_cnn.py             fine-tune MobileNetV2 (partA or full)
  feature_extraction.py       frozen features for the whole training split
  extract_study_features.py   Stage 2 feature sets (frozen and fine-tuned, part B)
  ga_feature_selection.py     one run of GA / random / ANOVA selection
  ft_selection_study.py       Stage 2 grid and reports
  final_evaluation.py         Stage 1 figures and test evaluation
  plot_confusion_matrix.py    confusion matrix of the end-to-end CNN
  export_demo_models.py       build the hybrid classifier for the demo
  demo_app.py                 Streamlit demonstration app
  check_environment.py, check_dataset.py
  train_svm.py, evaluate_test.py, compare_ga_experiments.py   legacy (Exp. 1 to 4)

data/
  raw/                        PlantVillage maize images (4 folders)
  figures/                    generated figures
  processed/
    split_manifest.csv        train / val / test split
    ft_partition.csv          part A / part B split of the training set
    features/                 frozen 1,280-d features, whole training split
    ga_*/                     Stage 1 experiments (indices, selected features, summary.json)
    final_eval/               Stage 1 results: final_summary.csv, tradeoff.png,
                              convergence.png, confusion_matrices.png
  processed_fz/               Stage 2, frozen features: features/, ga_fz_*/,
                              study_fz_{val,test}.{csv,png}
  processed_ft/               Stage 2, fine-tuned features: features/, ga_ft_*/,
                              study_ft_{val,test}.{csv,png}

models/
  mobilenetv2_full.{pt,_summary.json,_history.csv}    end-to-end CNN
  mobilenetv2_partA.{pt,_summary.json,_history.csv}   fine-tuned backbone
  demo_hybrid_svm.joblib, demo_manifest.json          created by export_demo_models.py
  legacy/                                             early SVMs and checkpoints
```

## References

- Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on
  plant health to enable the development of mobile disease diagnostics through
  machine learning and crowdsourcing*. arXiv. https://doi.org/10.48550/arXiv.1511.08060
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018).
  MobileNetV2: Inverted residuals and linear bottlenecks. *CVPR*, 4510–4520.
  https://doi.org/10.48550/arXiv.1801.04381
