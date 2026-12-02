import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/scratch/ibansal3/UniMiSSPlus/runs")
OUT = ROOT / "Practice3_Figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

def save(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved: {name}.png and {name}.pdf")

def read_metrics(path):
    text = Path(path).read_text(errors="replace")

    losses = {
        int(epoch): float(loss)
        for epoch, loss in re.findall(
            r"train_epoch(\d+):\s*lossTotal=([\d.]+)", text
        )
    }

    validation = {
        int(epoch): {
            "accuracy": float(acc),
            "auc": float(auc),
            "ap": float(ap),
        }
        for epoch, acc, auc, ap in re.findall(
            r"val(\d+):\s*vacc=([\d.]+),\s*"
            r"vauc=([\d.]+),\s*vAP=([\d.]+)",
            text
        )
    }
    return losses, validation

chest_loss, _ = read_metrics(
    ROOT / "2d_cls_finetune_01/training.log"
)

ricord_loss = {}
ricord_val = {}

for folder in [
    "3d_ricord_finetune_01",
    "3d_ricord_resume_27to29",
    "3d_ricord_resume_30to49",
]:
    loss, val = read_metrics(ROOT / folder / "training.log")
    ricord_loss.update(loss)
    ricord_val.update(val)

def plot_curve(data, key, title, ylabel, filename, best_epoch=None):
    epochs = sorted(data)
    values = [
        data[e][key] if key else data[e]
        for e in epochs
    ]

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, values, linewidth=2, marker="o", markersize=3)

    if best_epoch is not None and best_epoch in data:
        best_value = (
            data[best_epoch][key]
            if key else data[best_epoch]
        )
        plt.scatter(
            [best_epoch], [best_value],
            s=100, color="crimson", zorder=5,
            label=f"Selected checkpoint: epoch {best_epoch}"
        )
        plt.axvline(best_epoch, color="crimson",
                    linestyle="--", alpha=0.5)
        plt.legend()

    plt.title(title)
    plt.xlabel("Epoch (zero-indexed)")
    plt.ylabel(ylabel)
    plt.grid(alpha=0.25)
    save(filename)

# Figure 1
plot_curve(
    chest_loss, None,
    "ChestXR (2D): Training Loss",
    "Training loss",
    "01_ChestXR_Training_Loss"
)

# Figure 2
plot_curve(
    ricord_loss, None,
    "RICORD (3D): Training Loss Across 50 Epochs",
    "Training loss",
    "02_RICORD_Training_Loss",
    best_epoch=23
)

# Figure 3
plot_curve(
    ricord_val, "auc",
    "RICORD (3D): Validation ROC AUC",
    "Validation ROC AUC",
    "03_RICORD_Validation_AUC",
    best_epoch=23
)

# Figure 4
plot_curve(
    ricord_val, "accuracy",
    "RICORD (3D): Validation Accuracy",
    "Validation accuracy",
    "04_RICORD_Validation_Accuracy",
    best_epoch=23
)

# Figure 5: Official UniMiSS+ paper benchmarks
datasets = ["ChestXR (2D)", "RICORD (3D)"]
our_auc = [99.3705, 90.5203]
official_auc = [99.39, 89.92]

x = np.arange(len(datasets))
width = 0.32

plt.figure(figsize=(9, 5))
plt.bar(x - width/2, our_auc, width, label="Our experiment")
plt.bar(x + width/2, official_auc, width,
        label="Official UniMiSS+")

plt.xticks(x, datasets)
plt.ylabel("Test ROC AUC (%)")
plt.ylim(0, 110)
plt.title("UniMiSS+: Our Results vs Published Benchmarks")
plt.legend()
plt.grid(axis="y", alpha=0.2)

for i, (ours, official) in enumerate(zip(our_auc, official_auc)):
    plt.text(i - width/2, ours + 1, f"{ours:.2f}%",
             ha="center", fontsize=10)
    plt.text(i + width/2, official + 1, f"{official:.2f}%",
             ha="center", fontsize=10)

save("05_UniMiSS_Benchmark_Comparison")

# Figure 6: Final test metrics
metrics = ["Accuracy", "ROC AUC", "Average Precision"]
chest = [94.9009, 99.3705, 98.6296]
ricord = [85.7143, 90.5203, 96.2355]

x = np.arange(len(metrics))
plt.figure(figsize=(9, 5))
plt.bar(x - width/2, chest, width, label="ChestXR (2D)")
plt.bar(x + width/2, ricord, width, label="RICORD (3D)")

plt.xticks(x, metrics)
plt.ylabel("Test performance (%)")
plt.ylim(0, 110)
plt.title("Final Test Performance: 2D vs 3D")
plt.legend()
plt.grid(axis="y", alpha=0.2)

for i, (a, b) in enumerate(zip(chest, ricord)):
    plt.text(i - width/2, a + 1, f"{a:.2f}%",
             ha="center", fontsize=9)
    plt.text(i + width/2, b + 1, f"{b:.2f}%",
             ha="center", fontsize=9)

save("06_Final_Test_Performance")

print("\n===== DATA CHECK =====")
print(f"ChestXR training epochs: {len(chest_loss)}")
print(f"RICORD training epochs: {len(ricord_loss)}")
print(f"RICORD validation epochs: {len(ricord_val)}")
print(f"RICORD best validation AUC: "
      f"{max(v['auc'] for v in ricord_val.values()):.6f}")

print("\nAll figures saved to:", OUT)
