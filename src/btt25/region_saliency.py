"""Measure input gradients for the official frozen T15 GRU's CTC objective."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .alternative_encoders import ctc_for_trial
from .assets import sha256
from .ctc import ctc_minimum_frames
from .data import load_split_manifest, read_trial, write_json
from .inference import load_config, load_json
from .model import gaussian_kernel, load_encoder, output_length, smooth_valid
from .region_ablation import conditions
from .resources import BudgetExceeded, ResourceMonitor


def run(args):
    cfg = load_config(args.config)
    records = load_json(cfg["data_manifest"])
    split = load_split_manifest(cfg["split_manifest"], records)
    allowed = set(split["dev_tune"])
    rows = [r for r in records if r["split"] == "val" and r["trial_id"] in allowed]
    if len(rows) != len(allowed) or {r["trial_id"] for r in rows} != allowed:
        raise ValueError("Expected full tuning cohort")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA allocation is required")
    torch.set_num_threads(cfg["cpu_threads"])
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.resolved.yaml", {"score_split": "dev_tune", "split_hash": split["manifest_hash"],
               "checkpoint": cfg["checkpoint_hash"], "contract": cfg["contract_hash"],
               "data_manifest_sha256": sha256(cfg["data_manifest"]), "source_sha256": sha256(__file__),
               "objective": "mean CTC loss per reference phone; gradients taken on released features",
               "max_seconds": args.max_seconds})
    gradient, gradient_input = [], []
    ids, sessions, timings, skipped = [], [], [], []
    status = "failed"
    try:
        with ResourceMonitor(out / "resources.json", max_seconds=args.max_seconds) as monitor:
            model, upstream = load_encoder(cfg["checkpoint"], cfg["model_args"], "cuda", cfg["checkpoint_hash"])
            model.requires_grad_(False)
            if model.contract_hash != cfg["contract_hash"] or (model.patch_size, model.patch_stride) != (14, 4):
                raise ValueError("Unexpected official feature/encoder contract")
            transforms = upstream["dataset"]["data_transforms"]
            kernel = gaussian_kernel(transforms["smooth_kernel_std"], transforms["smooth_kernel_size"])
            for row in rows:
                monitor.check()
                started = perf_counter()
                item = read_trial(row, include_labels=True)
                target = item["phoneme_ids"]
                if output_length(row["input_length"], len(kernel), 14, 4) < ctc_minimum_frames(target):
                    skipped.append(row["trial_id"])
                    continue
                x = torch.from_numpy(item["features"]).cuda().unsqueeze(0).requires_grad_()
                day = [row["day_index"]]
                if not gradient:
                    model.gru.eval()
                    with torch.no_grad():
                        anchor = model(smooth_valid(x, kernel), day)
                # The CUDA GRU reserves its backward workspace only in training mode.
                # No weight is updated and recurrent dropout is deliberately disabled.
                model.gru.dropout = 0.
                model.gru.train()
                logits = model(smooth_valid(x, kernel), day)[0]
                if not gradient:
                    torch.testing.assert_close(logits, anchor[0], atol=1e-5, rtol=1e-5)
                loss = ctc_for_trial(logits.log_softmax(-1), target)
                g, = torch.autograd.grad(loss, x)
                scores = torch.stack((g.abs().mean((0, 1)), (g * x.detach()).abs().mean((0, 1)))).cpu().numpy()
                if scores.shape != (2, 512) or not np.isfinite(scores).all():
                    raise ValueError(f"Invalid input gradient for {row['trial_id']}")
                gradient.append(scores[0])
                gradient_input.append(scores[1])
                ids.append(row["trial_id"])
                sessions.append(row["session_id"])
                timings.append(perf_counter() - started)
            monitor.check()
        if load_json(out / "resources.json")["outcome"] != "complete":
            raise BudgetExceeded("Resource stop at shutdown")
        status = "complete"
    except BudgetExceeded:
        status = "budget_stopped"
        raise
    finally:
        if gradient:
            raw, scaled = np.asarray(gradient), np.asarray(gradient_input)
            np.savez_compressed(out / "trial_gradients.npz", trial_ids=ids, sessions=sessions,
                                absolute_gradient=raw, absolute_gradient_times_input=scaled, seconds=timings)
            channel = raw.mean(axis=0)
            channel_scaled = scaled.mean(axis=0)
            groups = {name: {"gradient_share": float(channel[list(features)].sum() / channel.sum()),
                             "gradient_input_share": float(channel_scaled[list(features)].sum() / channel_scaled.sum())}
                      for name, features in conditions().items() if name != "intact"}
        else:
            groups = {}
        write_json(out / "metrics.json", {"status": status, "trials_scored": len(gradient),
                                         "expected_trials": len(rows), "ctc_infeasible": len(skipped), "groups": groups})
        write_json(out / "ctc_infeasible.json", skipped)
        (out / "report.md").write_text(
            f"# Input gradients\n\nStatus {status}. Scored {len(gradient)} of {len(rows)} tuning trials. "
            f"Excluded {len(skipped)} CTC-infeasible targets. Scores describe the checkpoint's loss gradients.\n",
            encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-seconds", type=int, default=900)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
