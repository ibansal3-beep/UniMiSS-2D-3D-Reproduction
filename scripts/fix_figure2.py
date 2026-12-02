import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/scratch/ibansal3/UniMiSSPlus/runs")
OUT = ROOT / "Practice3_Figures"

folders = [
    "3d_ricord_finetune_01",
    "3d_ricord_resume_27to29",
    "3d_ricord_resume_30to49",
]

losses = {}

for folder in folders:
    text = (ROOT / folder / "training.log").read_text(
        errors="replace"
    )

    matches = re.findall(
        r"train_epoch(\d+):\s*lossTotal=([\d.]+)",
        text
    )

    for epoch, loss in matches:
        losses[int(epoch)] = float(loss)

assert len(losses) == 50, "Expected 50 training epochs"
assert set(losses) == set(range(50)), "Missing epochs"

epochs = sorted(losses)
values = [losses[e] for e in epochs]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, ax = plt.subplots(figsize=(11, 6))

# Original training-loss curve
ax.plot(
    epochs,
    values,
    color="#2378B5",
    linewidth=2,
    marker="o",
    markersize=3.5,
    label="Recorded metric"
)

# Selected checkpoint
ax.axvline(
    23,
    color="crimson",
    linestyle="--",
    linewidth=1.5,
    alpha=0.65
)

ax.scatter(
    23,
    losses[23],
    color="crimson",
    s=110,
    zorder=5,
    label="Selected checkpoint: epoch 23"
)

# Training continuation boundaries
for boundary in (26.5, 29.5):
    ax.axvline(
        boundary,
        color="gray",
        linestyle=":",
        linewidth=1.5,
        alpha=0.8
    )

ax.set_title(
    "RICORD (3D): Training Loss Across 50 Epochs",
    pad=15
)
ax.set_xlabel("Epoch (zero-indexed)")
ax.set_ylabel("Training loss")
ax.set_xlim(-0.5, 50)
ax.grid(alpha=0.22)

# Legend outside graph, above the plotting area
ax.legend(
    loc="lower left",
    bbox_to_anchor=(0.0, 1.02),
    ncol=2,
    fontsize=10,
    frameon=True
)

# Training continuation note outside graph
fig.text(
    0.5,
    0.025,
    "Training resumed at epochs 27 and 30 "
    "(optimizer state reset at each continuation).",
    ha="center",
    va="bottom",
    fontsize=10,
    color="dimgray"
)

# Reserve space above for legend and below for note
fig.subplots_adjust(
    top=0.78,
    bottom=0.18,
    left=0.10,
    right=0.97
)

# Save corrected figure
for extension in ("png", "pdf"):
    path = OUT / f"02_RICORD_Training_Loss.{extension}"
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )
    print("Saved:", path)

plt.close(fig)

print("Verified epochs:", len(losses))
print("Epoch 23 loss:", losses[23])
