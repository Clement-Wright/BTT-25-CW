"""Plot completed V5 geometry cells without filling missing results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np

from btt25.v5_matrix import GEOMETRY, GRIDS, PATCHES, SPECS, STRIDES
from btt25.v5_extensions import EXTENSIONS
from btt25.v5_clock import SOURCES


REGISTERED = {**SPECS, **EXTENSIONS, **{name: GEOMETRY[base] for name, base in SOURCES.items()}}
COMPACT_CONTRASTS = {
    "b20_p14_s4": ("b20_p20_s4", "b20_p30_s4", "learned14", "learned20", "b40_p8_s2"),
    "b20_p16_s4": ("b40_p8_s2",),
    "learned20": ("learned20_mean", "learned20_hann", "learned20_raw_residual", "learned20_static_bank",
                  "learned20_activity_bank", "learned20_spectral_bank", "learned20_morlet"),
    "b20_p14_s2": ("retention40",),
    "b20_p14_s3": ("retention60",),
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def measured(directory, elapsed_key, frames_key):
    path = directory / "predictions.jsonl"
    with path.open(encoding="utf-8") as stream:
        predictions = [json.loads(line) for line in stream]
    ids = {r["trial_id"] for r in predictions}
    elapsed = np.array([r[elapsed_key] for r in predictions], dtype=float)
    frames = np.array([r[frames_key] for r in predictions], dtype=int)
    if len(predictions) != 926 or len(ids) != 926 or not np.isfinite(elapsed).all() or (elapsed <= 0).any() or (frames <= 0).any():
        raise ValueError(f"Invalid request trace in {directory}")
    resource = load(directory / "resources.json")
    if resource["outcome"] != "complete":
        raise ValueError(f"Unfinished resource trace in {directory}")
    gpus = resource["gpu_summary"]
    if len(gpus) != 1:
        raise ValueError(f"Expected a single measured GPU in {directory}")
    gpu = gpus[0]
    stats = {f"p{p}_seconds": float(np.percentile(elapsed, p)) for p in (50, 90, 95, 99, 100)}
    report = {
        **stats, "mean_seconds": float(elapsed.mean()), "requests_per_timed_second": len(ids) / float(elapsed.sum()),
        "rtf": float(elapsed.sum() / (frames.sum() * .020)),
        "peak_cgroup_bytes": resource["peak_cgroup_bytes"], "peak_host_bytes": resource["peak_accounted_host_bytes"],
        "host_method": resource["method"], "host_ceiling_bytes": resource["host_ceiling_bytes"],
        "peak_tree_rss_bytes": resource["peak_tree_rss_bytes"], "peak_tree_pss_bytes": resource["peak_tree_pss_bytes"],
        "peak_cuda_allocated_bytes": resource["peak_cuda_allocated_bytes"],
        "peak_cuda_reserved_bytes": resource["peak_cuda_reserved_bytes"],
        "peak_owned_gpu_mib": gpu["peak_sampled_owned_processes_mib"],
        "peak_device_used_bytes": resource["peak_device_used_bytes"], "gpu": gpu["name"],
        "cores": resource["allocated_cpus"], "monitored_seconds": resource["elapsed_seconds"],
        "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return predictions, ids, report


def endpoints(root, expected_updates=2048):
    results = {}
    for file in sorted(root.glob("*/study/*/metrics.json")):
        row = json.loads(file.read_text(encoding="utf-8"))
        name = file.parent.name
        if row.get("status") != "complete":
            continue
        if name in results:
            raise ValueError(f"Multiple completed attempts for {name}; select one explicitly")
        if row["condition"] != name or row["updates"] != expected_updates or row["trials"] != 926:
            raise ValueError(f"Unexpected endpoint or tuning coverage for {name}")
        for key, edit, length in (("wer", "word_errors", "words"), ("per", "phone_errors", "phones")):
            counts = row["counts"]
            if not np.isclose(row[key], counts[edit] / counts[length], rtol=1e-8, atol=0):
                raise ValueError(f"Invalid corpus {key} for {name}")
        results[name] = row
    return results


def expanded_endpoints(root, results, compact_trials=None, split_hash=None):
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
                or (split_hash is not None and row["split_manifest_hash"] != split_hash)
                or row["phoneme"]["errors"] != results[name]["counts"]["phone_errors"]
                or row["phoneme"]["reference_length"] != results[name]["counts"]["phones"]
                or row["word"]["reference_length"] != results[name]["counts"]["words"]
                or row["word"]["errors"] / row["word"]["reference_length"] != row["wer"]):
            raise ValueError(f"Invalid expanded endpoint for {name}")
        predictions, _, performance = measured(directory, "elapsed_s", "raw_frames")
        if compact_trials is not None:
            expanded_trials = {r["trial_id"]: (r["raw_frames"], r["phoneme_ids"]) for r in predictions}
            if expanded_trials != compact_trials[name]:
                raise ValueError(f"Compact and expanded trial IDs, lengths, or phones differ for {name}")
        expanded[name] = {**row, "cached_p95_seconds": performance["p95_seconds"],
                          "peak_cgroup_bytes": performance["peak_cgroup_bytes"],
                          "peak_cuda_allocated_bytes": performance["peak_cuda_allocated_bytes"],
                          "performance": performance, "slurm_job": directory.relative_to(root).parts[0]}
    return expanded


def compact_endpoints(root, results):
    trials, performance, counts_by_trial, identities = {}, {}, {}, set()
    for path in root.glob("*/study/*/metrics.json"):
        name = path.parent.name
        if name not in results or load(path)["status"] != "complete":
            continue
        directory = path.parent
        provenance = load(directory / "provenance.json")
        identities.add(tuple(provenance[k] for k in ("split_hash", "membership_hash", "source_sha256", "seed")))
        predictions, _, stats = measured(directory, "elapsed_seconds", "source_frames")
        trials[name] = {r["trial_id"]: (r["source_frames"], r["phones"]) for r in predictions}
        counts_by_trial[name] = {r["trial_id"]: r["counts"] for r in predictions}
        counts = results[name]["counts"]
        for key in ("word_errors", "words", "phone_errors", "phones"):
            if counts[key] != sum(r["counts"][key] for r in predictions):
                raise ValueError(f"Saved prediction counts disagree for {name}: {key}")
        if not np.isclose(stats["mean_seconds"], results[name]["mean_pipeline_seconds"], rtol=1e-8, atol=0):
            raise ValueError(f"Saved request latency disagrees for {name}")
        performance[name] = {**stats, "slurm_job": directory.relative_to(root).parts[0]}
    if len(identities) != 1 or any(rows.keys() != next(iter(trials.values())).keys() for rows in trials.values()):
        raise ValueError("Compact endpoints have different trial IDs, membership, checkpoint, or seed")
    identity = dict(zip(("split_hash", "membership_hash", "source_sha256", "seed"), identities.pop(), strict=True))
    return trials, performance, identity, counts_by_trial


def write_compact_contrasts(counts_by_trial, destination, contrasts=COMPACT_CONTRASTS):
    fields = ("control", "condition", "metric", "delta_pp", "ci95_low_pp", "ci95_high_pp")
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for control, conditions in contrasts.items():
            for condition in conditions:
                if control not in counts_by_trial or condition not in counts_by_trial:
                    continue
                baseline = counts_by_trial[control]
                modified = counts_by_trial[condition]
                ids = sorted(baseline)
                for metric, edits, length in (("wer", "word_errors", "words"), ("per", "phone_errors", "phones")):
                    denominators = np.array([baseline[i][length] for i in ids])
                    if any(baseline[i][length] != modified[i][length] for i in ids):
                        raise ValueError(f"Different reference lengths for {control} and {condition}")
                    differences = np.array([modified[i][edits] - baseline[i][edits] for i in ids])
                    rng = np.random.default_rng(20261129)
                    samples = np.empty(10_000)
                    for start in range(0, len(samples), 500):
                        indices = rng.integers(len(ids), size=(500, len(ids)))
                        samples[start:start+500] = 100 * differences[indices].sum(axis=1) / denominators[indices].sum(axis=1)
                    low, high = np.percentile(samples, [2.5, 97.5])
                    writer.writerow(dict(zip(fields, (control, condition, metric,
                                                        100 * differences.sum() / denominators.sum(), low, high), strict=True)))


def write_comparison_csv(summary, dest, registered=REGISTERED):
    rows = []
    for name, spec in registered.items():
        item = summary.get(name, {})
        counts = item.get("counts", {})
        contract = item.get("contract", {})
        for decoder in ("compact", "expanded"):
            result = item if decoder == "compact" else item.get("expanded") or {}
            row = {"condition": name, "decoder": decoder, "status": "complete" if result else "pending",
                   "grid_ms": spec.grid_ms, "patch_bins": spec.patch, "stride_bins": spec.stride,
                   "emission_ms": contract.get("emission_ms", 20 if name == "learned20_event" else spec.grid_ms * spec.stride),
                   "per": result.get("per"), "wer": result.get("wer"), "trials": counts.get("trials") if result else None,
                   "word_errors": counts.get("word_errors") if decoder == "compact" else result.get("word", {}).get("errors"),
                   "words": counts.get("words") if result else None, "phone_errors": counts.get("phone_errors") if result else None,
                   "phones": counts.get("phones") if result else None,
                   "timing_scope": "features to compact text" if decoder == "compact" else "cached logits to expanded text",
                   "memory_scope": "final training and compact evaluation" if decoder == "compact" else "expanded decoding only"}
            rows.append({**row, **result.get("performance", {})})
    fields = dict.fromkeys(key for row in rows for key in row)
    with dest.open("w", newline="", encoding="utf-8") as stream:
        output = csv.DictWriter(stream, fieldnames=list(fields))
        output.writeheader()
        output.writerows(rows)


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


def plot_decoders(summary, output):
    cubes = np.full((2, len(GRIDS), len(STRIDES), len(PATCHES)), np.nan)
    for name, cfg in GEOMETRY.items():
        if name not in summary:
            continue
        pos = (GRIDS.index(cfg.grid_ms), STRIDES.index(cfg.stride), PATCHES.index(cfg.patch))
        cubes[0][pos] = summary[name]["wer"] * 100
        if summary[name]["expanded"]:
            cubes[1][pos] = summary[name]["expanded"]["wer"] * 100
    fig, axes = plt.subplots(3, 2, figsize=(14, 7.6), sharex=True, sharey="row", layout="constrained")
    cmap = plt.get_cmap("viridis_r").with_extremes(bad="#e7e9eb")
    low, high = np.nanmin(cubes), np.nanmax(cubes)
    for column, title in enumerate(("Compact CTC + KenLM", "Expanded CTC + DistilGPT2")):
        axes[0, column].set_title(title, loc="left", weight="bold")
        for i, grid in enumerate(GRIDS):
            ax = axes[i, column]
            image = ax.imshow(cubes[column, i], aspect="auto", cmap=cmap, vmin=low, vmax=max(low+.1, high))
            ax.set_yticks(range(len(STRIDES)), [f"{stride * grid} ms" for stride in STRIDES])
            for (y, x), val in np.ndenumerate(cubes[column, i]):
                if np.isfinite(val):
                    ax.text(x, y, f"{val:.1f}", ha="center", va="center", fontsize=8,
                            color="#111111" if image.norm(val) < .48 else "white")
        axes[-1, column].set_xticks(range(len(PATCHES)), PATCHES)
        axes[-1, column].set_xlabel("Patch length in bins")
    for i, label in enumerate(("10 ms held bins", "20 ms native bins", "40 ms averaged bins")):
        axes[i, 0].set_ylabel(f"{label}\nGRU interval")
    fig.colorbar(image, ax=axes, label="Corpus WER on dev_tune (%)", shrink=.8)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def plot_smoothers(summary, output):
    names = {"learned20": "Official Gaussian", "learned20_mean": "Five-bin average", "learned20_hann": "Hann",
             "learned20_raw_residual": "Raw residual", "learned20_static_bank": "Static filter bank",
             "learned20_activity_bank": "Activity-adaptive bank", "learned20_spectral_bank": "FFT-adaptive bank",
             "learned20_morlet": "Morlet-adaptive residual"}
    rows = [(label, summary[name]) for name, label in names.items() if name in summary]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    for i, (_, item) in enumerate(rows):
        axes[0].scatter(item["per"] * 100, i, color="#36475d", s=40, zorder=3)
        compact = item["wer"] * 100
        if item["expanded"]:
            expanded = item["expanded"]["wer"] * 100
            axes[1].hlines(i, expanded, compact, color="#c8d3db", linewidth=1.8)
            axes[1].scatter(expanded, i, color="#176780", s=40, zorder=3, label="Expanded" if i == 0 else None)
        axes[1].scatter(compact, i, color="#b56625", s=35, zorder=3, label="Compact" if i == 0 else None)
    axes[0].set_yticks(range(len(rows)), [label for label, _ in rows])
    axes[0].invert_yaxis()
    for ax, label in zip(axes, ("Phoneme error (%)", "Word error (%)"), strict=True):
        ax.set_xlabel(label)
        ax.grid(axis="x", color="#e3e8ed", linewidth=.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[1].legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncols=2, frameon=False)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def plot_performance(summary, output):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharey=True, layout="constrained")
    groups = {10: ("Held", "#968122", "^"), 20: ("Native", "#176780", "o"),
              40: ("Averaged", "#9a6051", "s"), None: ("Front-end/clock follow-ups", "#47338b", "D")}
    measures = (("p95_seconds", 1000), ("peak_host_bytes", 1e-9), ("peak_owned_gpu_mib", 1 / 1024))
    labels = (("Feature-to-text p95 (ms)", "Peak host RAM, training + compact (GB)", "Peak owned VRAM, training + compact (GiB)"),
              ("Cached-logit-to-text p95 (ms)", "Peak host RAM, expanded decoder (GB)", "Peak owned VRAM, expanded decoder (GiB)"))
    for i, decoder in enumerate(("compact", "expanded")):
        for j, (key, scale) in enumerate(measures):
            ax = axes[i, j]
            for grid, (group, color, marker) in groups.items():
                points = []
                for name, item in summary.items():
                    group_id = GEOMETRY[name].grid_ms if name in GEOMETRY else None
                    result = item if decoder == "compact" else item["expanded"]
                    if grid != group_id or result is None or result["performance"][key] is None:
                        continue
                    points.append((result["performance"][key] * scale, result["wer"] * 100))
                if points:
                    x, y = zip(*points, strict=True)
                    ax.scatter(x, y, alpha=.75, s=27, color=color, marker=marker, label=group)
            if key == "p95_seconds":
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5, 7)))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
                ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(labels[i][j], fontsize=9)
            ax.grid(color="#e3e8ed", linewidth=.7)
            ax.spines[["top", "right"]].set_visible(False)
        axes[i, 0].set_ylabel(f"{decoder.capitalize()} WER (%)")
    named = {name: handle for ax in axes.flat for handle, name in zip(*ax.get_legend_handles_labels(), strict=True)}
    fig.legend(named.values(), named.keys(), loc="outside upper center", ncols=4, frameon=False)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    results = endpoints(args.runs)
    common = ("counts", "contract", "updates", "checkpoint_sha256", "per", "wer",
              "mean_pipeline_seconds", "by_session", "by_corpus")
    trials, performance, identity, counts_by_trial = compact_endpoints(args.runs, results)
    expanded = expanded_endpoints(args.runs, results, trials, identity["split_hash"])
    if args.require_complete and (set(results) != set(REGISTERED) or set(expanded) != set(REGISTERED)):
        raise ValueError(f"Incomplete campaign. Compact missing: {sorted(set(REGISTERED)-results.keys())}. "
                         f"Expanded missing: {sorted(set(REGISTERED)-expanded.keys())}.")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {name: {**{field: row[field] for field in common}, "performance": performance[name], "expanded": expanded.get(name)}
               for name, row in results.items()}
    (args.output / "matrix.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output / "coverage.json").write_text(json.dumps({**identity, "registered": len(REGISTERED),
        "compact_complete": sorted(results), "expanded_complete": sorted(expanded)}, indent=2) + "\n", encoding="utf-8")
    write_comparison_csv(summary, args.output / "matrix.csv")
    write_compact_contrasts(counts_by_trial, args.output / "compact_contrasts.csv")
    for field in ("per", "wer"):
        plot(results, field, args.output / f"matrix_{field}.png")
    if any(name in GEOMETRY for name in expanded):
        plot({name: {"expanded_wer": row["wer"]} for name, row in expanded.items()},
             "expanded_wer", args.output / "matrix_expanded_wer.png")
    plot_decoders(summary, args.output / "matrix_decoders.png")
    plot_smoothers(summary, args.output / "matrix_smoothers.png")
    plot_performance(summary, args.output / "matrix_performance.png")


if __name__ == "__main__":
    main()
