# Preserving the pretrained GRU while adapting its inputs

The study starts with the official T15 checkpoint. Every trained arm uses 4,096 single-trial optimizer updates from the same feasible official training prefix, fixed seed 20261128 and the same 926-trial `dev_tune` allowlist. All arms use 20 ms released features, the 14-bin patch and frozen session transforms. Most use the official 80 ms cadence. Compact scoring uses the repaired Flashlight and training three-gram. Expanded scoring applies the fixed alignment-aware CTC and DistilGPT2 rule to the saved emissions. V1 and the V5 runs keep their original artifacts and manifests. V6 scores are exploratory.

## Comparisons

- **Training depth and loss.** Compare the V5 upper-layer policy, the first recurrent layer alone, all recurrent layers at half the V5 backbone learning rate, and the same all-layer policy with a KL penalty against the frozen official teacher. The KL compares the same frames at temperature 2 and uses a weight of 0.7 before temperature scaling. The official frozen result is an archival control. The four new controls share training data and update counts.
- **Front end.** Compare the first-layer control against the five-bin average, a raw residual, a direct quadrature wavelet branch, raw plus wavelets and a per-channel adaptive state filter. The raw and wavelet branches also have separate arms that train added parameters with the original model frozen. Raw and state filter outputs are measured relative to the final Gaussian-smoothed bin inside the patch. The state gain depends on each channel’s most recent five squared differences. This is a learned state filter with no explicit noise covariance estimate.
- **Direct spectral features.** A learned projection maps the released features to 32 latent channels. Six trailing Morlet filters cover 2–16 Hz over 13–49 bins. Their real and imaginary responses enter independently through extra columns of the GRU’s first input matrix. The Gaussian patch keeps its original columns. New columns start at zero. The filter observes data through the end of the complete Gaussian/patch window, and incomplete history is left-padded with zeros. The first neural output still needs 22 native bins. This measures phase-bearing fluctuations of released features.
- **Elapsed-time gate.** At 40 and 60 ms, compare ordinary gates, the V5 bias initialization and a gate that scales retention on every step. For update logit `u`, the implied time constant is `80 / softplus(-u)` milliseconds. The update fraction is `-expm1(-dt * softplus(-u) / 80)`. This preserves ordinary GRU behavior at 80 ms in the same arithmetic, with small floating-point differences between the custom and fused kernels. The 80 ms elapsed arm measures this matched kernel control. The gate can learn input- and state-dependent memory timescales. It makes no guarantee of invariant dynamics when the observed input or candidate hidden state changes between updates.

The primary comparisons are expanded WER and greedy PER. The compact WER and resource traces help interpret differences. Compare same-cadence controls before comparing the best across rates. Two additional 2,048-update arms repeat the upper-layer and all-layer controls with the first half of the same training order and the identical tuning IDs. This compares the training budget within V6. The V5 geometry study screened a different training prefix for CTC feasibility. Out-of-fold ranking, from-scratch training and an eligible independent validation set require separate studies. The related voice-synthesis release still has a different task and preprocessing contract.

The frozen-side arms train the appended weights at 0.0003. In the first-layer arms, the original and appended input columns use the same 0.000015 backbone rate, while the wavelet projection uses 0.0003. Comparing a frozen-side arm with its first-layer counterpart therefore compares two adaptation policies, including their learning rates.

Dryad's May 2026 update includes a 26.16 GB archive of the voice-synthesis sessions alongside the smaller control archive. The publisher describes processed features, session transcripts and word and syllable timings. Gilbreth returned HTTP 403 for the current README and both direct archive links. An authorized copy of the smaller control archive is enough to inspect the feature sampling and evaluate whether a within-task comparison is feasible. [Voice-synthesis dataset release](https://datadryad.org/dataset/doi:10.5061/dryad.2280gb64f)

## Reproduce on Gilbreth

The campaign uses `$RCAC_SCRATCH/btt-25-cw/v6-adaptation-20261129`. Stage a fresh read-only source snapshot containing the package, V4 decoder configs and decoder server. Preserve `staged-sources.sha256` and the scheduler receipts. This example reruns the first-layer 80 ms control on one A100.

```bash
cd "$RCAC_SCRATCH/btt-25-cw/v6-adaptation-20261129/source"
sbatch -A ieee-smcs -p a100-40gb --qos=normal --gpus-per-node=1 -c 4 \
  --mem=15000M --time=03:00:00 --signal=B:USR1@90 --array=1 \
  -o '../logs/train-%A_%a.out' hpc/gilbreth_v6_adaptation.sh train
```

Submit expanded scoring with `--array=1 --dependency=aftercorr:<TRAIN_ID>` and the same launcher followed by `expanded <TRAIN_ID>`. The production jobs set `BTT_V6_SOURCE` to the separate scoring snapshot. Match the array index to the insertion order of `CONDITIONS` in the source. Each training task profiles real training, checkpoint writes and compact decoding for 900 seconds before admission. For a stopped attempt, pass `--resume-from /path/to/old/study` to the training launcher in a new allocation with the same condition and seed. Record new job IDs and keep the old attempt. Confirm the checkpoint hash before resuming.
