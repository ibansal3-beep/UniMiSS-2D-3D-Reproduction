import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/scratch/ibansal3/UniMiSSPlus/runs")
OUT = ROOT / "Practice3_Figures"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {name}.png and {name}.pdf")

def read_metrics(path):
    text = Path(path).read_text(errors="replace")

    losses = {
        int(e): float(v)
        for e, v in re.findall(
            r"train_epoch(\d+):\s*lossTotal=([\d.]+)",
            text
        )
    }

    validation = {
        int(e): {
            "accuracy": float(acc),
            "auc": float(auc),
            "ap": float(ap)
        }
        for e, acc, auc, ap in re.findall(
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

stages = [
    ("3d_ricord_finetune_01", range(0, 27)),
    ("3d_ricord_resume_27to29", range(27, 30)),
    ("3d_ricord_resume_30to49", range(30, 50)),
]

for folder, expected in stages:
    loss, val = read_metrics(ROOT / folder / "training.log")

    expected = set(expected)
    assert set(loss) == expected, (
        f"Unexpected training epochs in {folder}: "
        f"{sorted(set(loss) ^ expected)}"
    )
    assert set(val) == expected, (
        f"Unexpected validation epochs in {folder}: "
        f"{sorted(set(val) ^ expected)}"
    )

    ricord_loss.update(loss)
    ricord_val.update(val)

assert len(chest_loss) == 30
assert len(ricord_loss) == 50
assert len(ricord_val) == 50

best_epoch = max(
    ricord_val,
    key=lambda e: ricord_val[e]["auc"]
)

assert best_epoch == 23

def add_stages(ax):
    for epoch in (27, 30):
        ax.axvline(
            epoch - 0.5,
            color="gray",
            linestyle=":",
            linewidth=1.5,
            alpha=0.8
        )

    ax.text(
        0.99, 0.03,
        "Training resumed at epochs 27 and 30\n"
        "(optimizer state reset)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="dimgray",
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            alpha=0.85
        )
    )

def plot_curve(data, metric, title, ylabel, filename,
               selected_epoch=None, stages=False):

    epochs = sorted(data)

    values = [
        data[e][metric] if metric else data[e]
        for e in epochs
    ]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    ax.plot(
        epochs,
        values,
        color="#2378B5",
        linewidth=2,
        marker="o",
        markersize=3.5,
        label="Recorded metric"
    )

    if stages:
        add_stages(ax)

    if selected_epoch is not None:
        value = (
            data[selected_epoch][metric]
            if metric else data[selected_epoch]
        )

        ax.axvline(
            selected_epoch,
            color="crimson",
            linestyle="--",
            linewidth=1.5,
            alpha=0.6
        )

        ax.scatter(
            selected_epoch,
            value,
            color="crimson",
            s=110,
            zorder=5,
            label=f"Selected checkpoint: epoch {selected_epoch}"
        )

    ax.set_title(title)
    ax.set_xlabel("Epoch (zero-indexed)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.22)

    if selected_epoch is not None:
        ax.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    save(fig, filename)

# FIGURE 1: 2D training loss
plot_curve(
    chest_loss,
    None,
    "ChestXR (2D): Training Loss",
    "Training loss",
    "01_ChestXR_Training_Loss"
)

# FIGURE 2: 3D training loss
plot_curve(
    ricord_loss,
    None,
    "RICORD (3D): Training Loss Across 50 Epochs",
    "Training loss",
    "02_RICORD_Training_Loss",
    selected_epoch=best_epoch,
    stages=True
)

# FIGURE 3: 3D validation AUC
plot_curve(
    ricord_val,
    "auc",
    "RICORD (3D): Validation ROC AUC",
    "Validation ROC AUC",
    "03_RICORD_Validation_AUC",
    selected_epoch=best_epoch,
    stages=True
)

# FIGURE 4: 3D validation accuracy
plot_curve(
    ricord_val,
    "accuracy",
    "RICORD (3D): Validation Accuracy",
    "Validation accuracy",
    "04_RICORD_Validation_Accuracy",
    selected_epoch=best_epoch,
    stages=True
)

# FIGURE 5: Published benchmark comparison
datasets = ["ChestXR (2D)", "RICORD (3D)"]

ours = np.array([99.3705, 90.5203])
official = np.array([99.39, 89.92])
uncertainty = np.array([1.50, 6.06])

x = np.arange(2)
width = 0.32

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(
    x - width / 2,
    ours,
    width,
    color="#2378B5",
    label="Our experiment"
)

bars2 = ax.bar(
    x + width / 2,
    official,
    width,
    color="#F28E2B",
    yerr=uncertainty,
    capsize=6,
    error_kw={"elinewidth": 1.5},
    label="Published UniMiSS+ (mean ± reported variation)"
)

ax.set_xticks(x, datasets)
ax.set_ylabel("Test ROC AUC (%)")
ax.set_ylim(0, 112)
ax.set_title("UniMiSS+: Experimental vs Published ROC AUC")
ax.grid(axis="y", alpha=0.2)
ax.legend(loc="upper right", fontsize=9)

for bar, value in zip(bars1, ours):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value:.2f}%",
        ha="center",
        fontsize=10
    )

for bar, value in zip(bars2, official):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        8,
        f"{value:.2f}%",
        ha="center",
        color="white",
        fontweight="bold",
        fontsize=10
    )

fig.text(
    0.5, 0.01,
    "Published uncertainty is shown as reported in the UniMiSS+ paper. "
    "Evaluation splits and protocols differ;\n"
    "the comparison is descriptive, not a controlled statistical comparison.",
    ha="center",
    fontsize=9,
    color="dimgray"
)

fig.tight_layout(rect=[0, 0.07, 1, 1])
save(fig, "05_UniMiSS_Benchmark_Comparison")

# FIGURE 6: Final test metrics
metrics = ["Accuracy", "ROC AUC", "Average Precision"]

chest = np.array([94.9009, 99.3705, 98.6296])
ricord = np.array([85.7143, 90.5203, 96.2355])

x = np.arange(3)
width = 0.32

fig, ax = plt.subplots(figsize=(10, 5.8))

bars1 = ax.bar(
    x - width / 2,
    chest,
    width,
    color="#2378B5",
    label="ChestXR (2D)"
)

bars2 = ax.bar(
    x + width / 2,
    ricord,
    width,
    color="#F28E2B",
    label="RICORD (3D)"
)

ax.set_xticks(x, metrics)
ax.set_ylabel("Test performance (%)")
ax.set_ylim(0, 110)
ax.set_title("Final Test Performance: 2D vs 3D")
ax.grid(axis="y", alpha=0.2)

# Legend outside plot to avoid overlapping labels
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.15),
    ncol=2,
    frameon=False
)

for bars in (bars1, bars2):
    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1,
            f"{value:.2f}%",
            ha="center",
            fontsize=10
        )

fig.tight_layout()
save(fig, "06_Final_Test_Performance")

print("\n===== VERIFICATION =====")
print("ChestXR training epochs:", len(chest_loss))
print("RICORD training epochs:", len(ricord_loss))
print("RICORD validation epochs:", len(ricord_val))
print("Selected checkpoint epoch:", best_epoch)
print(
    "Best validation AUC:",
    f"{ricord_val[best_epoch]['auc']:.6f}"
)
print("\nAll six corrected figures saved to:", OUT)
