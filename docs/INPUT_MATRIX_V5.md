# Input cadence, context and smoothing

The first comparisons keep the original 80 ms recurrent clock. Match the original checkpoint against a trained 14-bin control, a 20-bin patch, the learned rank-16 affine residual and softsign/tanh mixture, and their combination. Include Gaussian 25- and 30-bin combinations plus a 30-bin geometry control. Smoothing comparisons use the learned 20-bin combination. Test the centered five-bin mean, Hann, raw residual, a static filter bank and two input-dependent banks. Keep the official nine-bin valid output convention so filters preserve the same first eligible output. Gaussian smoothing precedes the affine transformation and activation.

The geometry matrix takes every combination of:

- Bin grids of 10 ms held, 20 ms native and 40 ms pair mean. Only the middle grid measures native acquisition.
- Patch sizes of 8, 9, 10, 11, 14, 16, 20, 21, 25 and 30 bins.
- Strides of 1, 2, 3 and 4 bins. Physical cadence is grid size multiplied by stride.

The 120 timing cells use the same Gaussian family and original affine and activation. The ten additional rows compare the front ends at 80 ms. Fit to the same official-training trial order screened for CTC feasibility under the most restrictive matrix geometry. Wider patches are interpolated to the pretrained 14 input positions. Score the fixed tuning allowlist with repaired beam 50 and the training three-gram. Preserve separate counts and per-trial emissions for the expanded decoder. The first primary comparison uses 2,048 training presentations per arm and seed 20261128. Keep the earlier frozen official control, existing evaluation memberships and report exposure unchanged.

The two adaptive banks compute per-group features inside each available window. The activity controller sees first and second differences, variance and trailing activity. The spectral controller also uses two coarse bands of a short Hann-windowed FFT. These bands describe fluctuations of the released features. Their frequency coverage is bounded by the 50 Hz released acquisition rate. Both banks learn signed residuals from aligned light Gaussian, wide Gaussian, Hann and unsmoothed center values. The output starts at the original Gaussian. The static bank has access to the same alternative filters and learns fixed coefficients.

[Variable bandwidth for spike-rate estimation](https://doi.org/10.1007/s10827-009-0180-4) · [Input-dependent filtering](https://openaccess.thecvf.com/content_CVPR_2020/html/Chen_Dynamic_Convolution_Attention_Over_Convolution_Kernels_CVPR_2020_paper.html)

For exact recovery of an archived V4 checkpoint use the source from revision `0937ed91e4ccf6ce542bb2cc3f230d9ab0e4b8bf`. The V5 matrix reuses the trainer with a distinct source identity that checkpoints verify before resuming.

## Run on Gilbreth

Stage `src/btt25`, `scripts/decode_worker.py`, `scripts/decoder_server.py`, the two `configs/phone_edit_*_v4.json` files and the three `hpc/gilbreth_v5_*.sh` launchers under `$RCAC_SCRATCH/btt-25-cw/v5-matrix-20261128/source`. Use a fresh campaign directory for any source changes after submission. These jobs reuse the established official training features, checkpoint, repaired decoder and environment.

```bash
cd "$RCAC_SCRATCH/btt-25-cw/v5-matrix-20261128/source"
mkdir -p ../logs
sbatch -A ieee-smcs -p a100-40gb --qos=normal --gres=gpu:1 -c 4 \
  --mem=15000M --time=02:00:00 --signal=B:USR1@90 --array=0-2%2 \
  -o '../logs/matrix-%A_%a.log' hpc/gilbreth_v5_array.sh
```

The first three array elements are the 80 ms comparisons. Elements 3–32 cover the rest of the factorial. Submit the supplemental array under standby after checking the pilot forecasts and queue availability. Resume a condition with a verified partial checkpoint by passing that condition and its original seed along with `--resume-from /path/to/old/study` to `gilbreth_v5_matrix.sh` in a new allocation. Submit conditions without checkpoints separately. Reuse completed conditions. Keep the original attempts in the ledger.

For a complete condition, pass its directory containing `metrics.json`, `predictions.jsonl`, and `logits/` to `hpc/gilbreth_v5_expanded.sh`. The launcher uses the measured V4 decoder timing for an admission estimate. It applies the fixed expanded CTC and DistilGPT2 rule to the saved emissions and scores the same `dev_tune` allowlist.

For the rest of the geometry matrix, `gilbreth_v5_grid_expanded.sh` takes the training array ID and resolves the matching completed task through `sacct`. Submit it with the same index range and an `aftercorr` dependency. The wrapper uses an immutable `scoring-source/hpc` launcher snapshot. A preempted training task must be resumed before its decoder run can proceed.

After collecting the private run directories, render the completed cells with the command below. Grey cells have no verified score. The renderer rejects duplicate endpoints and checks each corpus denominator before plotting.

```bash
python scripts/render_input_matrix_v5.py --runs runs/v5-matrix/runs --output runs/v5-matrix/summary
```

## Follow-up conditions

The next three front ends use the same 20-bin, 80 ms configuration and seed. The native projection initializes a full 20-bin GRU input matrix to reproduce interpolation into the 14 pretrained positions. The Morlet filter uses trailing 6 and 12 Hz wavelet magnitudes to modulate a raw-plus-Gaussian residual. The event head leaves the recurrent period at 80 ms and emits 20 ms updates from the latest transformed features. It starts by repeating the recurrent prediction and learns a gated residual. The ranker uses 256 official training trials and evaluates the saved V4 tune lists against their fixed 764-error control. See [current jobs](STATE.md).

The blank-calibration diagnostic changes only the blank logit by −0.50, −0.25, 0, +0.25 or +0.50 natural-log units. It compares the matched trained 40 ms and 80 ms controls on frozen emissions. The results include phone and word counts, insertions and deletions, and fraction of greedy frames assigned to blank. It saves all first-pass texts before opening the tuning references.

The 40 and 60 ms retention arms initialize the update gates so their constant-input bias contribution retains the same amount of state per 80 ms as the official model. For a gate with constant retention `z` at 80 ms, an interval of `dt` starts from retention `z ** (dt / 80)`. Only the bias is adapted by this rule. The actual gate also depends on the current input and hidden state. Compare these arms to the unmodified 14-bin timing cells at each cadence. [Time-warp analysis of recurrent gates](https://openreview.net/forum?id=SJcKhk-Ab)

## Native 10 ms data

The BTT25 release provides 20 ms features. The same participant's separate voice-synthesis study provides processed features acquired in 10 ms bins. Those features were already log-transformed, normalized and causally smoothed over 1.5 seconds. The archive also describes word and syllable timing annotations. A within-recording comparison could downsample these 10 ms features and hold physical patch duration and GRU cadence fixed. It would answer a question about this separate task and preprocessing pipeline. [BTT25 release](https://doi.org/10.5061/dryad.dncjsxm85) · [Voice-synthesis methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12369848/) · [10 ms archive](https://doi.org/10.5061/dryad.2280gb64f)

The 711 MB control archive returned HTTP 403 through the public file endpoint from Gilbreth. Dryad's API returned HTTP 401. Once `t15_control_experiment.zip` is available through Dryad, place it in private scratch, verify its checksum and inspect the `.mat` metadata before staging a separate study. The archive contains processed features and gives no access to 1 or 5 ms signal measurements.
