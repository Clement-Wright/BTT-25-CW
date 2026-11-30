"""Measure frozen T15 decoding sensitivity to electrode and modality masks."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .assets import sha256
from .benchmark import native_decoder
from .ctc import greedy_ctc
from .data import load_split_manifest, read_trial, reference_only, write_json
from .evaluation import edit_counts, normalize_text
from .inference import load_config, load_json
from .model import gaussian_kernel, load_encoder, output_length, smooth_valid
from .resources import ResourceMonitor


REGIONS = ("v6v", "area4", "55b", "d6v")
MODALITIES = ("tc", "sbp")


def conditions():
    # The organizer lists eight consecutive blocks of 64, modality first.
    blocks = {(region, modality): tuple(range(start, start + 64))
              for mi, modality in enumerate(MODALITIES)
              for ri, region in enumerate(REGIONS)
              for start in (256 * mi + 64 * ri,)}
    masks = {"intact": ()}
    for region in REGIONS:
        masks[region] = blocks[region, "tc"] + blocks[region, "sbp"]
    for modality in MODALITIES:
        masks[modality] = sum((blocks[region, modality] for region in REGIONS), ())
    masks.update({f"{region}_{modality}": channels for (region, modality), channels in blocks.items()})
    # Four disjoint masks, each with 16 paired electrodes per array.
    rng = np.random.default_rng(20261129)
    shuffled = [rng.permutation(range(i * 64, (i + 1) * 64)).tolist() for i in range(4)]
    for index in range(4):
        electrodes = [e for block in shuffled for e in block[16 * index:16 * (index + 1)]]
        masks[f"mixed{index + 1}"] = tuple(sorted(electrodes + [i + 256 for i in electrodes]))
    return masks


def run(args):
    config = load_config(args.config)
    records = load_json(config["data_manifest"])
    split = load_split_manifest(config["split_manifest"], records)
    allowed = set(split["dev_tune"])
    rows = [r for r in records if r["split"] == "val" and r["trial_id"] in allowed]
    if len(rows) != len(allowed):
        raise ValueError("Expected complete tuning membership")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA allocation is required")
    torch.set_num_threads(config["cpu_threads"])
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "logits").mkdir()
    channels = conditions()[args.condition]
    contract = {"grid_ms": 20, "patch": 14, "stride": 4, "emission_ms": 80, "classes": 41,
                "blank": 0, "intervention": "zero released z-scores before smoothing and session mixing",
                "channels": list(channels)}
    provenance = {"split_hash": split["manifest_hash"], "source_sha256": config["checkpoint_hash"],
                  "hashes": {p.name: sha256(p) for p in (Path(__file__), args.config, args.lexicon,
                                                           args.kenlm_model, Path(config["data_manifest"]))}}
    write_json(out / "provenance.json", provenance)
    write_json(out / "config.resolved.yaml", {"condition": args.condition, "contract": contract,
                                             "provenance": provenance, "beam": args.beam,
                                             "max_seconds": args.max_seconds, "score_split": "dev_tune"})
    result = {"status": "failed", "condition": args.condition, "contract": contract, "trials": 0}
    elapsed = []
    phones_total, words_total = Counter(), Counter()
    try:
        with ResourceMonitor(out / "resources.json", max_seconds=args.max_seconds) as monitor:
            model, upstream = load_encoder(config["checkpoint"], config["model_args"], "cuda",
                                           config["checkpoint_hash"])
            if (model.contract_hash != config["contract_hash"]
                    or (model.patch_size, model.patch_stride) != (14, 4)):
                raise ValueError("Expected the exact official checkpoint contract")
            transforms = upstream["dataset"]["data_transforms"]
            kernel = gaussian_kernel(transforms["smooth_kernel_std"], transforms["smooth_kernel_size"])
            if len(kernel) != 9:
                raise ValueError("Expected the exact nine-bin baseline kernel")
            mask = torch.tensor(channels, dtype=torch.long, device="cuda")
            with native_decoder(args, args.beam, out / "decoder.log") as (decode, setup):
                result["decoder"] = setup
                with (out / "predictions.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
                    with torch.inference_mode():
                        for record in rows:
                            monitor.check()
                            start = perf_counter()
                            trial = record["trial_id"]
                            x = torch.from_numpy(read_trial(record)["features"]).cuda().unsqueeze(0)
                            x.index_fill_(-1, mask, 0)
                            logits = model(smooth_valid(x, kernel), [record["day_index"]])[0].cpu().numpy()
                            frames = output_length(record["input_length"], len(kernel), 14, 4)
                            if logits.shape != (frames, 41) or not np.isfinite(logits).all():
                                raise ValueError(f"Invalid emissions for {trial}")
                            phones = greedy_ctc(logits.argmax(-1).tolist())
                            candidates = decode(trial, logits)["candidates"]
                            text = candidates[0]["text"] if candidates else ""
                            latency = perf_counter() - start
                            elapsed.append(latency)
                            path = Path("logits") / f'{record["official_order_index"]:05d}.npy'
                            np.save(out / path, logits, allow_pickle=False)
                            reference = reference_only(record)
                            p = edit_counts(reference["phoneme_ids"], phones)
                            w = edit_counts(normalize_text(reference["reference_text"]).split(),
                                            normalize_text(text).split())
                            phones_total.update(p)
                            words_total.update(w)
                            stream.write(json.dumps({"trial_id": trial, "session_id": record["session_id"],
                                "text": text, "phones": phones, "emission_frames": frames, "logits": path.as_posix(),
                                "logit_sha256": sha256(out / path), "status": "ok" if text else "empty",
                                "phone_counts": p, "word_counts": w, "elapsed_seconds": latency}) + "\n")
                            result["trials"] += 1
            monitor.check()
        if load_json(out / "resources.json")["outcome"] != "complete":
            raise RuntimeError("Resource monitor did not record completion")
        result["status"] = "complete"
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result.update(phone_counts=phones_total, word_counts=words_total,
                      per=phones_total["errors"] / phones_total["reference_length"] if phones_total else None,
                      wer=words_total["errors"] / words_total["reference_length"] if words_total else None,
                      p95_seconds=float(np.quantile(elapsed, .95)) if elapsed else None)
        write_json(out / "metrics.json", result)
        (out / "report.md").write_text(
            f"# Frozen-GRU input ablation\n\n{args.condition} · {result['status']} · "
            f"{result['trials']}/{len(rows)} tuning trials\n\n"
            f"PER {result['per']}, compact WER {result['wer']}, p95 {result['p95_seconds']} s.\n",
            encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "lexicon", "kenlm-model", "decoder-python", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--decoder-module-path", type=Path)
    parser.add_argument("--condition", required=True, choices=conditions())
    parser.add_argument("--max-seconds", type=int, default=900, choices=range(1, 901), metavar="SECONDS")
    parser.add_argument("--corpus-metadata", type=Path)
    parser.set_defaults(beam=50, nbest=10, beam_threshold=25., lm_weight=1., start_timeout=120., request_timeout=30.)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
