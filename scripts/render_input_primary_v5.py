"""Plot the paired WER changes for the 80 ms primary study."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

LABELS = {
    "b20_p20_s4": "20 bins, original input",
    "b20_p30_s4": "30 bins, original input",
    "learned14": "14 bins, learned input",
    "learned20": "20 bins, Gaussian",
    "learned20_mean": "20 bins, moving average",
    "learned20_hann": "20 bins, Hann",
    "learned20_raw_residual": "20 bins, raw residual",
    "learned20_static_bank": "20 bins, static bank",
    "learned20_activity_bank": "20 bins, activity-adaptive bank",
    "learned20_spectral_bank": "20 bins, FFT-adaptive bank",
    "learned25": "25 bins, learned input",
    "learned30": "30 bins, learned input",
}


def draw(source, output):
    data = json.loads(source.read_text(encoding="utf-8"))
    contrasts = data["contrasts"]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 6.2), layout="constrained")
    for ax, field, title in zip(axes, ("wer", "per"), ("Word error", "Phoneme error"), strict=True):
        ax.axvline(0, color="#64748b", linewidth=1)
        for position, name in enumerate(LABELS):
            row = contrasts[f"{name} vs b20_p14_s4"][field]
            center = row["delta"] * 100
            lower = row["paired_interval"]["lower"] * 100
            upper = row["paired_interval"]["upper"] * 100
            sky = "#ba691d" if lower > 0 else "#176780"
            ax.hlines(position, lower, upper, color=sky, linewidth=2)
            ax.plot(center, position, marker="o", color=sky, markersize=5)
        ax.grid(axis="x", color="#e3e8ed", linewidth=.8)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlabel("Change from trained 14-bin control (pp)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(LABELS)), LABELS.values())
    axes[0].invert_yaxis()
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.summary, args.output)
