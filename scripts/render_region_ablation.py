"""Verify and export paired compact and expanded ablation results."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from btt25.assets import sha256
from btt25.inference import load_json, read_jsonl
from btt25.region_ablation import conditions


def measurements(path, timings, counts, per, job):
    resource = load_json(path / "resources.json")
    gpu, = resource["gpu_summary"]
    if resource["outcome"] != "complete" or resource["host_ceiling_bytes"] > 16_000_000_000:
        raise ValueError(f"Ineligible resource trace for {path}")
    if len(timings) != 926 or not np.isfinite(timings).all() or min(timings) <= 0:
        raise ValueError(f"Invalid request timings for {path}")
    return {**counts, "per": per, "trials": len(timings), "job": job,
            **{f"p{q}_ms": float(np.percentile(timings, q)) * 1000 for q in (50, 90, 95, 99, 100)},
            "gpu": gpu["name"], "peak_host_bytes": resource["peak_accounted_host_bytes"],
            "host_ceiling_bytes": resource["host_ceiling_bytes"], "host_method": resource["method"],
            "peak_owned_gpu_mib": gpu["peak_sampled_owned_processes_mib"],
            "peak_cuda_allocated_bytes": resource["peak_cuda_allocated_bytes"],
            "peak_cuda_reserved_bytes": resource["peak_cuda_reserved_bytes"],
            "predictions_sha256": sha256(path / "predictions.jsonl")}


def collect(root, require_complete):
    registered = conditions()
    pairs = {}
    membership = None
    for score in sorted(root.glob("*/expanded/evaluation.json")):
        job = score.parents[1]
        compact, expanded = job / "study", score.parent
        c, e = (load_json(d / "metrics.json") for d in (compact, expanded))
        if c["status"] != "complete" or e["status"] != "complete":
            continue
        cp, ep = (read_jsonl(d / "predictions.jsonl") for d in (compact, expanded))
        origin = load_json(compact / "provenance.json")
        source = load_json(expanded / "provenance.json")["hashes"]
        s = load_json(score)
        if (len(cp) != len(ep) or len(cp) != 926 or len({r["trial_id"] for r in cp}) != 926
                or s["score_split"] != "dev_tune" or s["split_manifest_hash"] != origin["split_hash"]
                or s["prediction_coverage"] != 1 or s["evaluated_count"] != 926
                or source["matrix_input_predictions"] != sha256(compact / "predictions.jsonl")
                or source["matrix_input_metrics"] != sha256(compact / "metrics.json")):
            raise ValueError(f"Cache or coverage mismatch in job {job.name}")
        by_id = {r["trial_id"]: r["phoneme_ids"] for r in ep}
        if by_id != {r["trial_id"]: r["phones"] for r in cp}:
            raise ValueError(f"Phone predictions differ for job {job.name}")
        ids = (frozenset(by_id), origin["split_hash"], origin["source_sha256"])
        if membership is not None and ids != membership:
            raise ValueError(f"Mismatched tuning membership or checkpoint in {job.name}")
        membership = ids
        name = c["condition"]
        if name in pairs or c["contract"]["channels"] != list(registered[name]):
            raise ValueError(f"Duplicate condition or mismatched mask for {name}")
        p, w = Counter(), Counter()
        for row in cp:
            p.update(row["phone_counts"])
            w.update(row["word_counts"])
        if (p != c["phone_counts"] or w != c["word_counts"] or p != s["phoneme"]
                or p["reference_length"] != 26680 or w["reference_length"] != 6033
                or s["word"]["reference_length"] != 6033):
            raise ValueError(f"Corpus count mismatch for {name}")
        per = p["errors"] / p["reference_length"]
        rows = []
        for decoder, path, timings, words in (("compact", compact, [r["elapsed_seconds"] for r in cp], w),
                                                ("expanded", expanded, [r["elapsed_s"] for r in ep], s["word"])):
            counts = {f"{kind}_{key}": value for kind, table in (("word", words), ("phone", p))
                      for key, value in table.items()}
            rows.append({"condition": name, "decoder": decoder, "masked_features": len(registered[name]),
                         "wer": words["errors"] / words["reference_length"], "empty_text": sum(
                             not row.get("text") for row in (cp if decoder == "compact" else ep)),
                         **measurements(path, timings, counts, per, job.name)})
        pairs[name] = rows
    if "intact" not in pairs or (require_complete and pairs.keys() != registered.keys()):
        raise ValueError(f"Missing registered conditions: {sorted(registered.keys() - pairs.keys())}")
    baseline = pairs["intact"]
    result = []
    for name in registered:
        for row, control in zip(pairs.get(name, []), baseline):
            result.append({**row, "delta_per_pp": 100 * (row["per"] - control["per"]),
                           "delta_wer_pp": 100 * (row["wer"] - control["wer"])})
    return result


def plot(rows, path):
    import matplotlib.pyplot as plt

    indexed = {(row["condition"], row["decoder"]): row for row in rows}
    names = [name for name in conditions() if name != "intact" and (name, "compact") in indexed]
    labels = [name.replace("_tc", " · crossings").replace("_sbp", " · band power")
              .replace("area4", "Area 4").replace("mixed", "Mixed mask ")
              for name in names]
    labels = [{"tc": "All crossings", "sbp": "All band power"}.get(x, x) for x in labels]
    fig, (phones, words) = plt.subplots(1, 2, figsize=(9, max(4, .34 * len(names) + 1.4)),
                                        sharey=True, layout="constrained")
    y = np.arange(len(names))
    phones.barh(y, [indexed[n, "compact"]["delta_per_pp"] for n in names], color="#4a6679", height=.52)
    for decoder, offset, color in (("compact", -.14, "#b56625"), ("expanded", .14, "#176780")):
        words.barh(y + offset, [indexed[n, decoder]["delta_wer_pp"] for n in names],
                   color=color, label=decoder.capitalize(), height=.25)
    phones.set_yticks(y, labels)
    phones.invert_yaxis()
    phones.set_title("Phone recognition", loc="left", weight="bold")
    words.set_title("Word decoding", loc="left", weight="bold")
    phones.set_xlabel("Change in PER (percentage points)")
    words.set_xlabel("Change in WER (percentage points)")
    words.legend(frameon=False, loc="lower right")
    words.tick_params(axis="y", length=0)
    for axis in (phones, words):
        axis.axvline(0, color="#58646b", linewidth=.75)
        for name in ("d6v", "sbp", "d6v_sbp"):
            if name in names[:-1]:
                axis.axhline(names.index(name) + .5, color="#ccd4da", linewidth=.7)
        axis.grid(axis="x", alpha=.25)
        axis.spines[["right", "top"]].set_visible(False)
    fig.savefig(path, facecolor="white", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--skip-plot", action="store_true")
    args = parser.parse_args()
    rows = collect(args.runs, args.require_complete)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if len(rows) > 2 and not args.skip_plot:
        plot(rows, args.output / "region_ablation.png")


if __name__ == "__main__":
    main()
