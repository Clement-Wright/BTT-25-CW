"""Compare compact and expanded word error for each completed 80 ms condition."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from render_input_primary_v5 import LABELS


def draw(source, compact_reference, expanded_reference, output, evidence=None):
    data = json.loads(source.read_text(encoding="utf-8"))
    controls = {"b20_p14_s4": "14 bins, trained control", **LABELS}
    compact = json.loads(compact_reference.read_text(encoding="utf-8"))["conditions"]["baseline-s4"]
    expanded = json.loads(expanded_reference.read_text(encoding="utf-8"))["evaluation"]["overall"]["expanded_alignment"]
    if compact["counts"]["words"] != expanded["reference_length"] or expanded["trials"] != 926:
        raise ValueError("Frozen controls use different tuning denominators")
    rows = [("Frozen official checkpoint", compact["wer"], expanded["errors"] / expanded["reference_length"])]
    metrics = {}
    for key, label in controls.items():
        item = data[key]
        if item["expanded"] is None:
            raise ValueError(f"Missing expanded decoding for {key}")
        rows.append((label, item["wer"], item["expanded"]["wer"]))
        metrics[key] = item["expanded"]
    if evidence is not None:
        evidence.write_text(json.dumps({"score_split": "dev_tune", "scope": "cached logits to final text",
            "official_frozen_word_errors": expanded["errors"], "conditions": metrics}, indent=2) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9.5, 6.4), layout="constrained")
    ax.axhspan(-.54, .47, color="#eef4f8")
    for i, (_, compact, expanded) in enumerate(rows):
        compact, expanded = 100 * compact, 100 * expanded
        ax.hlines(i, expanded, compact, color="#c8d3db", linewidth=1.8)
        ax.scatter(expanded, i, s=36, color="#176780", zorder=3,
                   label="Expanded CTC + DistilGPT2" if i == 0 else None)
        ax.scatter(compact, i, s=28, color="#b56625", zorder=3,
                   label="Compact CTC + KenLM" if i == 0 else None)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Corpus WER on 926 tuning trials (%)")
    ax.grid(axis="x", color="#e3e8ed", linewidth=.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncols=2, frameon=False)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compact-reference", type=Path, default=Path("reports/temporal.json"))
    parser.add_argument("--expanded-reference", type=Path, default=Path("reports/expanded_phone_words.json"))
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    draw(args.summary, args.compact_reference, args.expanded_reference, args.output, args.evidence)
