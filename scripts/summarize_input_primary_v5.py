"""Check paired V5 training endpoints and export public aggregate evidence."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from btt25.comparison import _bootstrap
from btt25.evaluation import _by_id, _selection
from btt25.data import load_split_manifest
from btt25.inference import load_config, load_json, read_jsonl
from btt25.v5_matrix import PRIORITY
from render_input_matrix_v5 import endpoints


def summarize(root, configuration):
    config = load_config(configuration)
    records = load_json(config["data_manifest"])
    split = load_split_manifest(config["split_manifest"], records)
    trials = _selection(_by_id(records, "trial"), split, "dev_tune")
    ids = {row["trial_id"] for row in trials}
    groups = [(row["session_id"], row["block_id"]) for row in trials]
    results = endpoints(root)
    membership = set()
    conditions, counts = {}, {}
    for name in PRIORITY:
        stats = results[name]
        (path,) = root.glob(f"*/study/{name}/metrics.json")
        run = path.parent
        provenance = load_json(run / "provenance.json")
        membership.add(provenance["membership_hash"])
        if (provenance["split_hash"] != split["manifest_hash"]
                or provenance["source_sha256"] != config["checkpoint_hash"]):
            raise ValueError("Unexpected split or parent model")
        predictions = _by_id(read_jsonl(run / "predictions.jsonl"), name)
        if set(predictions) != ids:
            raise ValueError(f"Incomplete predictions for {name}")
        counts[name] = [predictions[trial["trial_id"]]["counts"] for trial in trials]
        for key in ("word_errors", "words", "phone_errors", "phones"):
            if sum(item[key] for item in counts[name]) != stats["counts"][key]:
                raise ValueError(f"Prediction totals disagree for {name}: {key}")
        resources = load_json(run / "resources.json")
        conditions[name] = {
            **{k: stats[k] for k in ("per", "wer", "counts", "by_session", "by_corpus",
                                      "contract", "checkpoint_sha256", "updates", "mean_pipeline_seconds")},
            "job_id": run.parents[1].name,
            "predictions_sha256": hashlib.sha256((run / "predictions.jsonl").read_bytes()).hexdigest(),
            "median_pipeline_seconds": float(np.median([r["elapsed_seconds"] for r in predictions.values()])),
            "p95_pipeline_seconds": float(np.percentile([r["elapsed_seconds"] for r in predictions.values()], 95)),
            "resources": {k: resources[k] for k in ("peak_cgroup_bytes", "peak_tree_rss_bytes",
                         "peak_cuda_allocated_bytes", "elapsed_seconds", "host_ceiling_bytes")},
        }
    if len(membership) != 1:
        raise ValueError("Primary conditions differ in training membership")
    contrasts = {}
    pairs = [(n, "b20_p14_s4") for n in PRIORITY if n != "b20_p14_s4"]
    pairs.extend((n, "learned20") for n in PRIORITY if n.startswith("learned20_"))
    for variant, control in pairs:
        metrics = {}
        for error, denominator, key in (("word_errors", "words", "wer"), ("phone_errors", "phones", "per")):
            a, b = (np.array([r[error] for r in counts[n]]) for n in (control, variant))
            ref_a, ref_b = (np.array([r[denominator] for r in counts[n]]) for n in (control, variant))
            if not np.array_equal(ref_a, ref_b):
                raise ValueError("Reference length disagreement")
            metrics[key] = {
                "delta": float((b.sum() - a.sum()) / ref_a.sum()),
                "helped": int((b < a).sum()), "harmed": int((b > a).sum()),
                "paired_interval": _bootstrap(a, b, ref_a, groups, np.random.default_rng(20261129), 2000),
            }
        contrasts[f"{variant} vs {control}"] = metrics
    return {"score_split": "dev_tune", "split_hash": split["manifest_hash"], "trials": len(trials),
            "membership_hash": membership.pop(), "conditions": conditions, "contrasts": contrasts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = summarize(args.runs, args.config)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
