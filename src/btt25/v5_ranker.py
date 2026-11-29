"""Fit one phoneme-aware selector on official-training candidates and replay V4 tuning lists."""
import argparse
from collections import Counter
from itertools import islice
import json
from hashlib import sha256 as hash_bytes
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp

from .assets import sha256
from .benchmark import feature_encoder, native_decoder
from .comparison import _bootstrap
from .data import attach_corpus_metadata, load_split_manifest, reference_only, write_json
from .evaluation import _by_id, _selection, edit_counts, normalize_text
from .inference import load_config, load_json, read_jsonl
from .phone_edit_candidates import Neighbors, Trigram
from .phone_word_fusion import assemble
from .qwen_scorer import cluster_guard
from .rescoring import DistilGPT2Scorer
from .resources import ResourceMonitor
from .train_v2 import trial_order


def design(scores):
    ctc = np.array([r["union_acoustic"][1] for r in scores])
    peak = np.array([r["union_acoustic"][0] for r in scores])
    language = np.array([r["neural_logprob"] for r in scores])
    words = np.array([max(1, len(r["text"].split())) for r in scores])
    tokens = np.array([max(1, r["token_count"]) for r in scores])
    proposed = np.array([r["native_acoustic"] is None for r in scores], dtype=float)
    base = ctc + 1.25 * language
    x = np.stack((ctc, language, (ctc - peak) / words, ctc / words, language / tokens,
                  words, proposed), axis=1)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite archived candidate scores")
    return base, x - x.mean(axis=0)


def candidate_edits(scores, reference):
    return np.array([edit_counts(reference, normalize_text(r["text"]).split())["errors"] for r in scores])


def fit(packets):
    matrices = [design(scores) for scores, _ in packets if scores]
    targets = []
    for scores, edits in packets:
        if scores:
            w = np.exp(-(edits - edits.min()))
            targets.append(w / w.sum())
    scale = np.concatenate([x for _, x in matrices]).std(axis=0).clip(min=.1)
    matrices = [(base, x / scale) for base, x in matrices]

    def objective(weights):
        loss, grad = 0., np.zeros_like(weights)
        for (base, x), y in zip(matrices, targets, strict=True):
            z = base + x @ weights
            norm = logsumexp(z)
            loss += norm - y @ z
            grad += x.T @ (np.exp(z - norm) - y)
        count = len(matrices)
        return loss / count + .05 * (weights @ weights), grad / count + .1 * weights

    result = minimize(objective, np.zeros(len(scale)), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, scale


def run(args):
    cluster_guard()
    cfg = load_config(args.config)
    records = load_json(cfg["data_manifest"])
    if cfg.get("corpus_metadata"):
        records = attach_corpus_metadata(records, cfg["corpus_metadata"])
    split = load_split_manifest(cfg["split_manifest"], records)
    tune = _selection(_by_id(records, "trial"), split, "dev_tune")
    train = list(islice(trial_order([r for r in records if r["split"] == "train"]), 256))
    if len({r["trial_id"] for r in train}) != 256 or {r["trial_id"] for r in tune} & {r["trial_id"] for r in train}:
        raise ValueError("Expected disjoint training and tuning identities")
    cached = _by_id(read_jsonl(args.cache), "frozen tuning scores")
    if set(cached) != {r["trial_id"] for r in tune}:
        raise ValueError("Expected exact archived tuning membership")
    registration = load_json(args.registration)
    edits = load_json(args.proposals)
    lm_manifest = load_json(args.train_lm_manifest)
    if (lm_manifest["source_split"] != "official train only" or sha256(args.train_text) != lm_manifest["text_sha256"]
            or sha256(args.arpa) != lm_manifest["arpa_sha256"] or sha256(args.kenlm_model) != lm_manifest["binary_sha256"]):
        raise ValueError("Unexpected training LM assets")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.resolved.yaml", {"training_examples": 256, "score_split": "dev_tune",
               "method": "regularized listwise model with fixed original acoustic and LM score as offset",
               "target": "softmax of negative word edit counts", "l2": .1, "decoder": registration})
    training_ids = [r["trial_id"] for r in train]
    write_json(out / "provenance.json", {"training_ids_sha256": hash_bytes(
        "\n".join(training_ids).encode()).hexdigest(), "split_hash": split["manifest_hash"],
        "checkpoint_sha256": cfg["checkpoint_hash"], "candidate_archive_sha256": sha256(args.cache),
        "source_sha256": sha256(Path(__file__)), "training_encoder_exposure": "Official parent saw official train"})
    forcer = []
    with ResourceMonitor(out / "resources.json", max_seconds=3250) as monitor:
        encoder = feature_encoder(cfg)
        scorer = DistilGPT2Scorer(args.distil, device="cuda:0", dtype=torch.bfloat16)
        if scorer.metadata["revision"] != registration["model_revision"]:
            raise ValueError("Unexpected scorer revision")
        lex = Neighbors(args.lexicon, Counter(args.train_text.read_text(encoding="utf-8").split()), edits)
        lm = Trigram(args.arpa)
        with native_decoder(args, 250, out / "decoder.log") as (search, _):
            with (out / "training-candidates.jsonl").open("x", buffering=1, encoding="utf-8") as stream:
                for record in train:
                    monitor.check()
                    trial = record["trial_id"]
                    emissions, _ = encoder(record)
                    native = search(trial, emissions)["candidates"]
                    original, pool, _ = assemble(native, emissions, lex, lm, edits, registration)
                    texts = list(pool)
                    model_scores = scorer.score_many(texts, batch_size=registration["batch_size"])
                    rows = [{"text": t, "native_acoustic": original.get(t), "union_acoustic": pool[t],
                             "neural_logprob": score["log_likelihood"], "token_count": score["token_count"]}
                            for t, score in zip(texts, model_scores, strict=True)]
                    ref = normalize_text(reference_only(record)["reference_text"]).split()
                    errors = candidate_edits(rows, ref)
                    stream.write(json.dumps({"trial_id": trial, "scores": rows, "errors": errors.tolist()}) + "\n")
                    forcer.append((rows, errors))
        vector, scale = fit(forcer)
        write_json(out / "ranker.json", {"weights": vector.tolist(), "scales": scale.tolist()})
        fixed, trained, lengths, oracle, groups = [], [], [], [], []
        with (out / "predictions.jsonl").open("x", buffering=1, encoding="utf-8") as stream:
            for record in tune:
                monitor.check()
                trial = record["trial_id"]
                ref = normalize_text(reference_only(record)["reference_text"]).split()
                scores = cached[trial]["scores"]
                word_edits = candidate_edits(scores, ref)
                if scores:
                    base, x = design(scores)
                    i, j = int(base.argmax()), int((base + (x / scale) @ vector).argmax())
                    control, selected = scores[i]["text"], scores[j]["text"]
                    a, b, bound = int(word_edits[i]), int(word_edits[j]), int(word_edits.min())
                else:
                    control = selected = ""
                    a = b = bound = len(ref)
                fixed.append(a)
                trained.append(b)
                oracle.append(bound)
                lengths.append(len(ref))
                groups.append((record["session_id"], record["block_id"]))
                stream.write(json.dumps({"trial_id": trial, "text": selected, "baseline": control,
                             "errors": b, "baseline_errors": a, "reference_length": len(ref)}) + "\n")
    if load_json(out / "resources.json")["outcome"] != "complete" or sum(fixed) != 764 or sum(lengths) != 6033:
        raise RuntimeError("Failed resource check or archived control did not reproduce")
    interval = _bootstrap(np.array(fixed), np.array(trained), np.array(lengths), groups,
                          np.random.default_rng(20261129), 2000)
    write_json(out / "metrics.json", {"status": "complete", "word_errors": sum(trained), "words": sum(lengths),
               "baseline_errors": sum(fixed), "oracle_errors": sum(oracle), "trials": len(tune),
               "interval": interval, "trials_helped": sum(b < a for a, b in zip(fixed, trained)),
               "trials_harmed": sum(b > a for a, b in zip(fixed, trained))})
    (out / "report.md").write_text(f"# Candidate ranker\n\nSelected {sum(trained)} edits over {sum(lengths)} words. "
                                   f"The archived control had {sum(fixed)} errors.\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "distil", "lexicon", "arpa", "train-text", "train-lm-manifest", "kenlm-model",
                 "decoder-python", "decoder-module-path", "registration", "proposals", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.set_defaults(beam=250, beam_threshold=25., nbest=50, lm_weight=2., start_timeout=120.,
                        request_timeout=30.)
    run(parser.parse_args())
