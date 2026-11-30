"""Count matched phoneme confusions in saved T15 ablation predictions."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from btt25.comparison import _bootstrap
from btt25.data import TOKENS, load_split_manifest, reference_only
from btt25.evaluation import edit_counts, normalize_text
from btt25.inference import load_config, load_json, read_jsonl
from btt25.temporal_analysis import align


CONTRASTS = {
    "voicing, matched place and manner": (("P", "B"), ("T", "D"), ("K", "G"), ("F", "V"),
                                         ("S", "Z"), ("SH", "ZH"), ("TH", "DH"), ("CH", "JH")),
    "place, voiceless stops": (("P", "T"), ("P", "K"), ("T", "K")),
    "place, voiced stops": (("B", "D"), ("B", "G"), ("D", "G")),
}
VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())


def summarize(predictions, references):
    substitutions, seen, errors = Counter(), Counter(), Counter()
    ids = {p["trial_id"] for p in predictions}
    if len(ids) != len(predictions) or ids != references.keys():
        raise ValueError("Predictions must cover exactly the tuning references")
    for row in predictions:
        operations = Counter()
        for source, dest in align(references[row["trial_id"]], row["phones"]):
            source = TOKENS[source] if source is not None else None
            dest = TOKENS[dest] if dest is not None else None
            if source is not None:
                seen[source] += 1
                errors[source] += int(source != dest)
            if source is None:
                operations["insertions"] += 1
            elif dest is None:
                operations["deletions"] += 1
            elif source != dest:
                operations["substitutions"] += 1
                substitutions[source, dest] += 1
        if any(operations[key] != row["phone_counts"][key]
               for key in ("insertions", "deletions", "substitutions")):
            raise ValueError(f"Backtrace disagrees with scored counts for {row['trial_id']}")
    for name, pairs in CONTRASTS.items():
        symbols = {p for pair in pairs for p in pair}
        count = sum(substitutions[a, b] + substitutions[b, a] for a, b in pairs)
        yield name, count, sum(seen[p] for p in symbols)
    for name, symbols in (("all vowel deletions or substitutions", VOWELS),
                          ("all consonant deletions or substitutions", set(TOKENS[1:-1]) - VOWELS)):
        yield name, sum(errors[p] for p in symbols), sum(seen[p] for p in symbols)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    trials = load_json(config["data_manifest"])
    split = load_split_manifest(config["split_manifest"], trials)
    allowed = set(split["dev_tune"])
    selected = {r["trial_id"]: r for r in trials if r["split"] == "val" and r["trial_id"] in allowed}
    if selected.keys() != allowed:
        raise ValueError("Incomplete tuning membership")
    refs = {key: reference_only(row) for key, row in selected.items()}
    phonemes = {key: r["phoneme_ids"] for key, r in refs.items()}
    words = {key: normalize_text(r["reference_text"]).split() for key, r in refs.items()}
    sessions = [r["session_id"] for r in selected.values()]
    outcomes, paired = {}, {}
    for directory in sorted(args.runs.glob("*/study")):
        receipt = load_json(directory / "metrics.json")
        if receipt["status"] != "complete":
            continue
        label = receipt["condition"]
        expanded = directory.parent / "expanded"
        if not (expanded / "evaluation.json").is_file() or load_json(expanded / "metrics.json")["status"] != "complete":
            continue
        if label in outcomes:
            raise ValueError(f"Duplicate paired result for {label}")
        origin = load_json(directory / "provenance.json")
        if origin["split_hash"] != split["manifest_hash"] or origin["source_sha256"] != config["checkpoint_hash"]:
            raise ValueError(f"Wrong split or checkpoint in {directory}")
        compact_rows = read_jsonl(directory / "predictions.jsonl")
        outcomes[label] = list(summarize(compact_rows, phonemes))
        compact_by_id = {r["trial_id"]: r for r in compact_rows}
        expanded_by_id = {r["trial_id"]: r for r in read_jsonl(expanded / "predictions.jsonl")}
        if expanded_by_id.keys() != selected.keys():
            raise ValueError(f"Expanded membership differs for {label}")
        per = np.array([compact_by_id[key]["phone_counts"]["errors"] for key in selected])
        compact = np.array([compact_by_id[key]["word_counts"]["errors"] for key in selected])
        expanded_word = np.array([edit_counts(words[key], normalize_text(expanded_by_id[key]["text"]).split())["errors"]
                                  for key in selected])
        if expanded_word.sum() != load_json(expanded / "evaluation.json")["word"]["errors"]:
            raise ValueError(f"Expanded word count does not round-trip for {label}")
        paired[label] = (per, compact, expanded_word)
    if "intact" not in outcomes:
        raise ValueError("Missing intact control")
    with args.output.open("x", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("condition", "contrast", "errors", "reference_phones", "rate", "delta_pp"))
        for condition, rows in outcomes.items():
            for (label, count, total), (baseline_label, control, reference) in zip(rows, outcomes["intact"], strict=True):
                if (label, total) != (baseline_label, reference) or not total:
                    raise ValueError(f"Mismatched denominator in {condition}")
                writer.writerow((condition, label, count, total, count / total, 100 * (count - control) / total))
    with args.output.with_name("paired_intervals.csv").open("x", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("condition", "metric", "delta_pp", "session_ci95_low_pp", "session_ci95_high_pp",
                         "sessions", "better_trials", "worse_trials"))
        n_phones = np.array([len(r) for r in phonemes.values()])
        n_words = np.array([len(r) for r in words.values()])
        for name, arms in paired.items():
            for metric, after, before, n in zip(("per", "compact_wer", "expanded_wer"), arms,
                                                paired["intact"], (n_phones, n_words, n_words), strict=True):
                ci = _bootstrap(before, after, n, sessions, np.random.default_rng(20261129), 2000)
                writer.writerow((name, metric, 100 * (after - before).sum() / n.sum(),
                                 100 * ci["lower"], 100 * ci["upper"], ci["units"],
                                 int((after < before).sum()), int((after > before).sum())))


if __name__ == "__main__":
    main()
