import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
data = json.loads((PROJECT_ROOT / "models" / "mobilenetv2_full_summary.json").read_text())

cm = np.array(data["test"]["confusion_matrix"], dtype=int)
class_names = ["Gray Leaf Spot", "Common Rust", "Northern Leaf Blight", "Healthy"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.8,
})

fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=300)
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())

# Colorbar
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Image count", fontsize=11.5, labelpad=8)
cbar.ax.tick_params(labelsize=10.5)

# Ticks & labels
ax.set_xticks(np.arange(len(class_names)))
ax.set_yticks(np.arange(len(class_names)))
ax.set_xticklabels(class_names, rotation=28, ha="right", fontsize=11)
ax.set_yticklabels(class_names, fontsize=11)
ax.set_xlabel("Predicted class", fontsize=12.5, labelpad=10)
ax.set_ylabel("True class", fontsize=12.5, labelpad=10)

# Subtle cell gridlines
ax.set_xticks(np.arange(-0.5, len(class_names), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(class_names), 1), minor=True)
ax.grid(which="minor", color="white", linestyle="-", linewidth=1.8)
ax.tick_params(which="minor", bottom=False, left=False)

# Cell annotations (count + recall %)
row_sums = cm.sum(axis=1, keepdims=True)
thresh = cm.max() * 0.55
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        val = int(cm[i, j])
        pct = val / row_sums[i, 0] * 100
        text = f"{val}\n({pct:.1f}%)" if i == j else f"{val}"
        ax.text(
            j, i, text,
            ha="center", va="center",
            fontsize=11.5 if i == j else 10.5,
            color="white" if val > thresh else "#111827",
        )

acc = data["test"].get("accuracy")
f1 = data["test"].get("macro_f1")
if acc is not None and f1 is not None:
    ax.set_title(
        f"Test Accuracy: {acc * 100:.2f}%   Macro-F1: {f1:.4f}",
        fontsize=12, pad=10, color="#111827"
    )

fig.tight_layout()
out_dir = PROJECT_ROOT / "data" / "figures"
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "mobilenetv2_full_confusion.png", dpi=300, bbox_inches="tight")