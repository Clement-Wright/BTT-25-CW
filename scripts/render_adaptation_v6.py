"""Verify V6 endpoints and plot controlled adaptation comparisons."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from btt25.v4_rate import RateSpec
from btt25.v6_adaptation import CONDITIONS
from render_input_matrix_v5 import (compact_endpoints, endpoints, expanded_endpoints,
                                    write_compact_contrasts, write_comparison_csv)


PANELS = {
    "Layer and loss": [
        ("upper80", "Upper layers"), ("first80", "First layer"), ("all80", "All layers"),
        ("distill80", "All + distillation"), ("elapsed80", "All + elapsed gate"),
    ],
    "Front end": [
        ("first80", "Gaussian control"), ("raw_frozen80", "Raw · frozen"),
        ("raw_first80", "Raw · first layer"), ("mean_first80", "Five-bin mean"),
        ("wave_frozen80", "Wavelets · frozen"), ("wave_first80", "Wavelets · first layer"),
        ("raw_wave_first80", "Raw + wavelets"), ("state_first80", "Adaptive state"),
    ],
    "Faster recurrence": [
        (f"{gate}{ms}", f"{ms} ms · {label}") for ms in (40, 60)
        for gate, label in (("ordinary", "ordinary"), ("bias", "bias init"), ("elapsed", "elapsed gate"))
    ],
}
CONTRASTS = {
    "all80": ("distill80", "elapsed80"),
    "upper80": ("first80", "all80"),
    "first80": ("raw_first80", "mean_first80", "wave_first80", "raw_wave_first80", "state_first80"),
    "ordinary40": ("bias40", "elapsed40"),
    "ordinary60": ("bias60", "elapsed60"),
}
SHORT_ARMS = ("upper80", "all80")


def plot(summary, dest):
    fig, axes = plt.subplots(3, 2, figsize=(10.8, 11), layout="constrained",
                             gridspec_kw={"height_ratios": [5, 8, 6], "width_ratios": [2, 1]})
    colors = {"Compact": "#b56625", "Expanded": "#176780", "PER": "#36475d"}
    for (title, rows), (wer, per) in zip(PANELS.items(), axes, strict=True):
        wer.set_title(title, loc="left", weight="bold")
        for index, (key, _) in enumerate(rows):
            if key not in summary:
                continue
            row = summary[key]
            x = 100 * row["wer"]
            wer.scatter(x, index, color=colors["Compact"], label="Compact")
            if row["expanded"]:
                y = 100 * row["expanded"]["wer"]
                wer.hlines(index, y, x, color="#becbd2", linewidth=1.6, zorder=1)
                wer.scatter(y, index, color=colors["Expanded"], zorder=2, label="Expanded")
            per.scatter(100 * row["per"], index, color=colors["PER"], zorder=2)
        wer.set_yticks(range(len(rows)), [label for _, label in rows])
        per.set_yticks(range(len(rows)), [])
        for axis in (wer, per):
            axis.set_ylim(len(rows) - .45, -.55)
            axis.grid(axis="x", color="#e3e8ed", linewidth=.8)
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.tick_params(axis="y", length=0)
    for col, label in enumerate(("Corpus word error (%)", "Corpus phone error (%)")):
        left, right = axes[0, col].get_xlim()
        for axis in axes[1:, col]:
            lo, hi = axis.get_xlim()
            left, right = min(left, lo), max(right, hi)
        padding = .025 * (right - left)
        for axis in axes[:, col]:
            axis.set_xlim(left - padding, right + padding)
        axes[-1, col].set_xlabel(label)
    handles = {label: handle for axis in axes[:, 0]
               for handle, label in zip(*axis.get_legend_handles_labels(), strict=True)}
    fig.legend(handles.values(), handles.keys(), loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(dest, dpi=180, facecolor="white")
    plt.close(fig)


def collect(root, registered, updates, require_complete):
    results = endpoints(root, expected_updates=updates)
    if not results.keys() <= registered.keys():
        raise ValueError(f"Unexpected trained conditions in {root}")
    compact_trials, timing, identity, counts = compact_endpoints(root, results)
    expanded = expanded_endpoints(root, results, compact_trials, identity["split_hash"])
    if require_complete and (results.keys() != registered.keys() or expanded.keys() != registered.keys()):
        raise ValueError(f"Missing compact {sorted(registered.keys() - results.keys())}, "
                         f"expanded {sorted(registered.keys() - expanded.keys())}")
    summary = {name: {**row, "expanded": expanded.get(name), "performance": timing[name]}
               for name, row in results.items()}
    coverage = {**identity, "compact_complete": sorted(results), "expanded_complete": sorted(expanded),
                "registered": len(registered), "updates": updates}
    return summary, coverage, counts


def memberships(root):
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in root.glob("*/study/membership.json")]
    if not rows or any(row != rows[0] for row in rows[1:]):
        raise ValueError(f"Cannot verify a common training order in {root}")
    return rows[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--short-runs", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    registered = {name: RateSpec(stride=cfg.stride) for name, cfg in CONDITIONS.items()}
    summary, coverage, counts = collect(args.runs, registered, 4096, args.require_complete)
    if args.short_runs:
        short_registered = {name: registered[name] for name in SHORT_ARMS}
        short, short_coverage, _ = collect(args.short_runs, short_registered, 2048, args.require_complete)
        long_ids, short_ids = memberships(args.runs), memberships(args.short_runs)
        if (long_ids["train"][:2048] != short_ids["train"] or len(short_ids["train"]) != 2048
                or long_ids["dev_tune"] != short_ids["dev_tune"]
                or any(coverage[key] != short_coverage[key] for key in ("split_hash", "source_sha256", "seed"))):
            raise ValueError("Training budget comparison uses different trial order, evaluation IDs or model")
        coverage["short_budget"] = short_coverage
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n", encoding="utf-8")
    if args.short_runs:
        write_comparison_csv(short, output / "results_2048.csv", short_registered)
    write_comparison_csv(summary, output / "results.csv", registered)
    write_compact_contrasts(counts, output / "paired_compact.csv", CONTRASTS)
    plot(summary, output / "adaptation.png")


if __name__ == "__main__":
    main()
