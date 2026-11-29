"""Measure how blank log-odds affect word and phone errors on frozen emissions."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from btt25.assets import sha256
from btt25.benchmark import native_decoder
from btt25.ctc import greedy_ctc
from btt25.data import attach_corpus_metadata, load_split_manifest, reference_only, write_json
from btt25.evaluation import _by_id, _selection, evaluate_predictions
from btt25.inference import load_config, load_json, read_jsonl
from btt25.resources import ResourceMonitor


OFFSETS = (0., -.50, -.25, .25, .50)


def run(args):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run in a Gilbreth allocation")
    cfg = load_config(args.config)
    manifest = load_json(cfg["data_manifest"])
    if cfg.get("corpus_metadata"):
        manifest = attach_corpus_metadata(manifest, cfg["corpus_metadata"])
    split = load_split_manifest(cfg["split_manifest"], manifest)
    tune = _selection(_by_id(manifest, "features"), split, "dev_tune")
    sources = {}
    for directory in args.sources:
        metrics = load_json(directory / "metrics.json")
        source = _by_id(read_jsonl(directory / "predictions.jsonl"), directory.name)
        if (directory.name in sources or metrics["status"] != "complete"
                or set(source) != {row["trial_id"] for row in tune}):
            raise ValueError(f"Missing, duplicate or incomplete source: {directory}")
        if load_json(directory / "provenance.json")["split_hash"] != split["manifest_hash"]:
            raise ValueError("First-pass tuning membership changed")
        sources[directory.name] = directory, source
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.resolved.yaml", {"score_split": "dev_tune", "blank_id": 0,
        "blank_offsets_natural_log": OFFSETS, "sources": list(sources), "beam": 50, "nbest": 10,
        "lm_weight": 2., "beam_threshold": 25., "latency_boundary": "cached logit read through lexical result"})
    digests = {name: hashlib.sha256() for name in sources}
    output = {name: {offset: [] for offset in OFFSETS} for name in sources}
    state = {"status": "incomplete", "trials_per_condition": len(tune), "conditions": {}}
    try:
        with ResourceMonitor(out / "resources.json", max_seconds=1500) as monitor, ExitStack() as stack:
            streams = {(name, offset): stack.enter_context((out / f"{name}_{offset:+.2f}.jsonl").open(
                "x", buffering=1, encoding="utf-8")) for name in sources for offset in OFFSETS}
            search, _ = stack.enter_context(native_decoder(args, 50, out / "decoder.log"))
            for index, row in enumerate(tune):
                trial = row["trial_id"]
                for name, (directory, rows) in sources.items():
                    monitor.check()
                    started = perf_counter()
                    saved = rows[trial]
                    relative = Path("logits") / f'{row["official_order_index"]:05d}.npy'
                    if Path(saved["logits"]) != relative:
                        raise ValueError("Unexpected emission path")
                    logits = np.load(directory / relative, allow_pickle=False)
                    if (logits.dtype != np.float32 or logits.shape != (saved["emission_frames"], 41)
                            or not np.isfinite(logits).all() or greedy_ctc(logits.argmax(-1)) != saved["phones"]):
                        raise ValueError("Cached emission failed validation")
                    digests[name].update(trial.encode() + b"\0" + hashlib.sha256(logits.tobytes()).digest())
                    read_s = perf_counter() - started
                    for i in range(len(OFFSETS)):
                        offset = OFFSETS[(index+i) % len(OFFSETS)]
                        started = perf_counter()
                        adjusted = logits.copy()
                        adjusted[:, 0] += np.float32(offset)
                        path = adjusted.argmax(-1)
                        candidates = search(trial, adjusted)["candidates"]
                        text = candidates[0]["text"] if candidates else ""
                        prediction = {"trial_id": trial, "text": text, "status": "ok" if text else "empty", "phoneme_status": "ok",
                            "phoneme_ids": greedy_ctc(path), "argmax_blank_frames": int((path == 0).sum()),
                            "frames": len(path), "cached_logit_to_text_s": read_s + perf_counter() - started}
                        output[name][offset].append(prediction)
                        streams[name, offset].write(json.dumps(prediction, allow_nan=False)+"\n")
        if load_json(out / "resources.json")["outcome"] != "complete":
            raise RuntimeError("Resource stop at shutdown")
        references = {r["trial_id"]: reference_only(r) for r in tune}
        for name, offsets in output.items():
            baseline = sources[name][1]
            state["conditions"][name] = {}
            for offset, rows in offsets.items():
                metrics = evaluate_predictions(rows, manifest, split, lambda r: references[r["trial_id"]],
                                               score_split="dev_tune")["metrics"]
                state["conditions"][name][str(offset)] = {**metrics,
                    "frames": sum(r["frames"] for r in rows),
                    "argmax_blank_frames": sum(r["argmax_blank_frames"] for r in rows),
                    "text_differences_from_training_decoder": sum(r["text"] != baseline[r["trial_id"]]["text"] for r in rows),
                    "p95_cached_logit_to_text_s": float(np.percentile([r["cached_logit_to_text_s"] for r in rows], 95))}
        state["status"] = "complete"
    finally:
        write_json(out / "provenance.json", {"split_hash": split["manifest_hash"], "source_sha256": sha256(Path(__file__)),
            "lexicon_sha256": sha256(args.lexicon), "lm_sha256": sha256(args.kenlm_model),
            "ordered_logits_sha256": {name: h.hexdigest() for name, h in digests.items()}})
        write_json(out / "metrics.json", state)
        counts = "\n".join(f"- {name}, offset {offset}: {m['word']['errors']} word edits, {m['phoneme']['errors']} phone edits"
                           for name, offsets in state["conditions"].items() for offset, m in offsets.items())
        (out / "report.md").write_text(f"# CTC blank log-odds\n\n{state['status']} on dev_tune.\n\n{counts}\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "lexicon", "kenlm-model", "decoder-python", "decoder-module-path", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.set_defaults(beam=50, nbest=10, beam_threshold=25., lm_weight=2., start_timeout=120., request_timeout=30.)
    run(parser.parse_args())
