"""Recheck completed expanded V6 endpoints and compute paired word error intervals."""
import argparse
from pathlib import Path

import numpy as np

from btt25.assets import sha256
from btt25.comparison import _bootstrap
from btt25.data import load_split_manifest, reference_only, write_json
from btt25.evaluation import _by_id, _selection, edit_counts, normalize_text
from btt25.inference import load_config, load_json, read_jsonl


PAIRS = {
    "upper80": ("first80", "all80", "upper80_2048"),
    "all80": ("distill80", "elapsed80", "all80_2048"),
    "first80": ("raw_first80", "mean_first80", "wave_first80", "raw_wave_first80", "state_first80"),
    "ordinary40": ("bias40", "elapsed40"),
    "bias40": ("elapsed40",),
    "ordinary60": ("bias60", "elapsed60"),
    "bias60": ("elapsed60",),
}


def load_counts(runs, labels, split_hash, suffix=""):
    compact = {sha256(p): p.parent.name for p in runs.glob("*/study/*/metrics.json")
               if load_json(p)["status"] == "complete"}
    expected_ids = set(labels)
    counts = {}
    evidence = {}
    for path in sorted(runs.glob("*/expanded/evaluation.json")):
        if load_json(path.with_name("metrics.json"))["status"] != "complete":
            continue
        provenance = load_json(path.with_name("provenance.json"))
        name = compact[provenance["hashes"]["matrix_input_metrics"]] + suffix
        if name in counts:
            raise ValueError(f"Duplicate decoder endpoint {name}")
        evaluation = load_json(path)
        if (evaluation["score_split"] != "dev_tune" or evaluation["split_manifest_hash"] != split_hash
                or evaluation["evaluated_count"] != len(labels) or evaluation["prediction_coverage"] != 1):
            raise ValueError(f"Wrong tuning coverage for {name}")
        predictions_path = path.with_name("predictions.jsonl")
        predictions = _by_id(read_jsonl(predictions_path), "V6 expanded prediction")
        if set(predictions) != expected_ids:
            raise ValueError(f"Inconsistent prediction IDs for {name}")
        errors = np.array([
            edit_counts(ref, normalize_text(predictions[i]["text"]).split()
                        if predictions[i]["status"] == "ok" else [])["errors"]
            for i, ref in labels.items()
        ])
        if errors.sum() != evaluation["word"]["errors"] or sum(map(len, labels.values())) != evaluation["word"]["reference_length"]:
            raise ValueError(f"Recomputed word counts disagree for {name}")
        counts[name] = errors
        evidence[name] = {"evaluation_sha256": sha256(path), "predictions_sha256": sha256(predictions_path)}
    return counts, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "runs", "short-runs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    records = load_json(cfg["data_manifest"])
    split = load_split_manifest(cfg["split_manifest"], records)
    selected = _selection(_by_id(records, "record"), split, "dev_tune")
    labels = {row["trial_id"]: normalize_text(reference_only(row)["reference_text"]).split() for row in selected}
    lengths = np.array([len(ref) for ref in labels.values()])
    ids = list(labels)
    sessions = [row["session_id"] for row in selected]
    counts, evidence = load_counts(args.runs, labels, split["manifest_hash"])
    shorter, short_evidence = load_counts(args.short_runs, labels, split["manifest_hash"], "_2048")
    counts.update(shorter)
    evidence.update(short_evidence)
    result = []
    for baseline, arms in PAIRS.items():
        for arm in arms:
            a, b = counts[baseline], counts[arm]
            result.append({"control": baseline, "condition": arm, "control_edits": int(a.sum()),
                           "condition_edits": int(b.sum()), "delta": float((b.sum() - a.sum()) / lengths.sum()),
                           "trials_helped": int((b < a).sum()), "trials_harmed": int((b > a).sum()),
                           "trial_ci": _bootstrap(a, b, lengths, ids, np.random.default_rng(20261129), 10000),
                           "session_ci": _bootstrap(a, b, lengths, sessions, np.random.default_rng(20261129), 10000)})
    write_json(args.output, {"score_split": "dev_tune", "split_hash": split["manifest_hash"],
                            "trials": len(ids), "words": int(lengths.sum()), "evidence": evidence, "paired": result})


if __name__ == "__main__":
    main()
