"""Plot completed V5 geometry cells without filling missing results."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from btt25.v5_matrix import GEOMETRY, GRIDS, PATCHES, STRIDES


def endpoints(root):
    results = {}
    for file in sorted(root.glob("*/study/*/metrics.json")):
        row = json.loads(file.read_text(encoding="utf-8"))
        name = file.parent.name
        if row.get("status") != "complete":
            continue
        if name in results:
            raise ValueError(f"Multiple completed attempts for {name}; select one explicitly")
        if row["condition"] != name or row["updates"] != 2048 or row["trials"] != 926:
            raise ValueError(f"Unexpected endpoint or tuning coverage for {name}")
        for key, edit, length in (("wer", "word_errors", "words"), ("per", "phone_errors", "phones")):
            counts = row["counts"]
            if not np.isclose(row[key], counts[edit] / counts[length], rtol=1e-8, atol=0):
                raise ValueError(f"Invalid corpus {key} for {name}")
        results[name] = row
    return results


def expanded_endpoints(root, results):
    sources = {hashlib.sha256(path.read_bytes()).hexdigest(): path.parent.name
               for path in root.glob("*/study/*/metrics.json") if path.parent.name in results}
    expanded = {}
    for path in sorted(root.glob("*/**/expanded/evaluation.json")):
        directory = path.parent
        completion = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
        name = sources.get(provenance["hashes"]["matrix_input_metrics"])
        if completion["status"] != "complete" or name is None:
            continue
        if name in expanded:
            raise ValueError(f"Multiple completed expanded decoders for {name}")
        row = json.loads(path.read_text(encoding="utf-8"))
        if (row["score_split"] != "dev_tune" or row["evaluated_count"] != 926
                or row["prediction_coverage"] != 1 or completion["saved_predictions"] != 926
                or row["phoneme"]["errors"] != results[name]["counts"]["phone_errors"]
                or row["word"]["reference_length"] != results[name]["counts"]["words"]
                or row["word"]["errors"] / row["word"]["reference_length"] != row["wer"]):
            raise ValueError(f"Invalid expanded endpoint for {name}")
        with (directory / "predictions.jsonl").open(encoding="utf-8") as stream:
            predictions = [json.loads(line) for line in stream]
        if len(predictions) != 926 or len({r["trial_id"] for r in predictions}) != 926:
            raise ValueError(f"Incomplete expanded prediction file for {name}")
        resources = json.loads((directory / "resources.json").read_text(encoding="utf-8"))
        expanded[name] = {**row, "cached_p95_seconds": float(np.percentile([r["elapsed_s"] for r in predictions], 95)),
                          "peak_cgroup_bytes": resources["peak_cgroup_bytes"],
                          "peak_cuda_allocated_bytes": resources["peak_cuda_allocated_bytes"]}
    return expanded


def plot(results, field, destination):
    cubes = np.full((len(GRIDS), len(STRIDES), len(PATCHES)), np.nan)
    for name, cfg in GEOMETRY.items():
        if name in results:
            cubes[GRIDS.index(cfg.grid_ms), STRIDES.index(cfg.stride), PATCHES.index(cfg.patch)] = 100 * results[name][field]
    if np.isnan(cubes).all():
        raise ValueError("No completed geometry cells")
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    cmap = plt.get_cmap("viridis_r").with_extremes(bad="#e7e9eb")
    low, high = np.nanmin(cubes), np.nanmax(cubes)
    for ax, grid, values, label in zip(axes, GRIDS, cubes, ("10 ms held", "20 ms native", "40 ms averaged"), strict=True):
        image = ax.imshow(values, aspect="auto", cmap=cmap, vmin=low, vmax=max(low + .1, high))
        ax.set_title(label, loc="left")
        ax.set_yticks(range(len(STRIDES)), [f"{stride} · {stride * grid} ms" for stride in STRIDES])
        for (i, j), value in np.ndenumerate(values):
            if np.isfinite(value):
                shade = image.norm(value)
                ax.text(j, i, f"{value:.1f}", ha="center", va="center",
                        color="#111111" if shade < .48 else "white", fontsize=8)
    axes[-1].set_xticks(range(len(PATCHES)), PATCHES)
    axes[-1].set_xlabel("Patch length in bins")
    axes[1].set_ylabel("Stride in bins and GRU update interval")
    metric = {"per": "PER", "wer": "Compact WER", "expanded_wer": "Expanded WER"}[field]
    fig.colorbar(image, ax=axes, label=f"Tuning {metric} (%)", shrink=.8)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = endpoints(args.runs)
    common = ("counts", "contract", "updates", "checkpoint_sha256", "per", "wer",
              "mean_pipeline_seconds", "by_session", "by_corpus")
    expanded = expanded_endpoints(args.runs, results)
    summary = {name: {**{field: row[field] for field in common}, "expanded": expanded.get(name)}
               for name, row in results.items()}
    (args.output / "matrix.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for field in ("per", "wer"):
        plot(results, field, args.output / f"matrix_{field}.png")
    if any(name in GEOMETRY for name in expanded):
        plot({name: {"expanded_wer": row["wer"]} for name, row in expanded.items()},
             "expanded_wer", args.output / "matrix_expanded_wer.png")


if __name__ == "__main__":
    main()
