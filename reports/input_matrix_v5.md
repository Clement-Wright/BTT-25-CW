# Timing matrix and smoothing comparisons

The matrix varies ten patch widths and four recurrent strides at each of three input grids. Each condition trains for 2,048 matched updates and evaluates the same 926 `dev_tune` trials. There are 120 geometry cells and 15 additional front-end and clock conditions. The 10 ms grid holds each original 20 ms bin twice. The 40 ms grid averages adjacent original bins. Only the 20 ms grid uses the released features at their original resolution.

[Per-configuration measurements and coverage](input_matrix_v5.csv) · [Verified endpoint list](input_matrix_v5_coverage.json) · [Run commands](../docs/INPUT_MATRIX_V5.md)

## Both decoders on the timing grid

Grey cells are awaiting verified results. The compact decoder uses repaired Flashlight with the training KenLM. Expanded decoding uses the same model emissions with a fixed candidate expansion and DistilGPT2 alignment-scoring rule. The plots use a shared WER scale. Both decoders have the same greedy PER within a condition because they receive the same phone emissions.

![Compact and expanded WER by input grid, patch width and recurrent interval](figures/input_matrix_v5_decoders.png)

![Greedy PER by input grid, patch width and recurrent interval](figures/input_matrix_v5_per.png)

## Completed smoothing and cadence follow-ups

The table includes the original 14-bin training control. Each result uses 6,033 reference words and 26,680 reference phones. Peak host memory uses the monitor’s accounted bytes. Peak VRAM is summed across sampled processes owned by the job. The CSV also records raw cgroup peaks and PyTorch allocated and reserved bytes.

| Condition | PER | Compact WER | Expanded WER | p95 compact / expanded | Peak host RAM compact / expanded | Peak owned VRAM compact / expanded |
|---|---:|---:|---:|---:|---:|---:|
| Trained 14-bin, 80 ms control | 10.39% | 17.92% | 13.43% | 105 / 321 ms | 9.78 / 1.71 GB | 2.35 / 0.90 GiB |
| Native 20-bin GRU projection | 11.36% | 19.36% | 15.10% | 106 / 280 ms | 9.76 / 2.25 GB | 2.70 / 1.00 GiB |
| Morlet-adaptive residual | 11.02% | 18.83% | 14.75% | 108 / 326 ms | 10.81 / 3.08 GB | 2.21 / 1.12 GiB |
| Event-gated 20 ms emissions, 80 ms recurrence | 14.43% | 90.50% | 38.12% | 155 / 472 ms | 10.29 / 3.36 GB | 2.21 / 0.98 GiB |
| Clock-adjusted GRU, 40 ms | 11.77% | 24.27% | 16.86% | 157 / 311 ms | 9.60 / 2.42 GB | 2.62 / 1.08 GiB |
| Clock-adjusted GRU, 60 ms | 10.51% | 18.98% | 13.86% | 106 / 263 ms | 9.82 / 3.29 GB | 2.44 / 0.95 GiB |

The widened input matrix did not recover the 20-bin model’s accuracy loss. It made 27 more expanded word edits than the interpolated 20-bin Gaussian model. The Morlet residual scored 14.75% expanded WER, compared with 14.22% for the five-bin average and 14.34% for the raw residual. The event head decoded all trials with both decoders. Expanded scoring reduced its word substitutions from 4,803 to 1,995 with 14.43% PER in both runs. The 60 ms gate initialization came closest to the 80 ms trained control in this set, at 836 versus 810 expanded word edits. The unchanged models at 40 and 60 ms are the direct controls for the gate initialization.

![Phoneme and word errors for each 20-bin smoother](figures/input_matrix_v5_smoothers.png)

At 80 ms, widening the original front end from 14 to 20 bins added 0.61 points of compact WER. Widening it to 30 bins added 2.55 points (paired 95% interval 1.75 to 3.37). Within the learned 20-bin family, the raw residual lowered compact WER by 1.11 points relative to its Gaussian control (−1.73 to −0.53). The intervals for the activity, FFT and Morlet variants each spanned zero. The separate 40 ms gate initialization reduced PER by 1.79 points (−2.16 to −1.43) against the unadjusted 40 ms model. Its compact WER difference was −0.70 points (−1.71 to +0.31).

The paired intervals use 10,000 resamples of the same 926 tuning trials. Each resample sums its edits and reference lengths before taking their ratio. These exploratory intervals are unadjusted for multiple comparisons and cover variation across trials for one trained seed. [Compact decoder paired contrasts](input_matrix_v5_compact_contrasts.csv)

## Speed and memory scope

Compact latency covers feature read, transfer, preprocessing, encoder inference and word search. Expanded latency covers cached-logit read, candidate search, DistilGPT2 and selection. Both use one completed request per trial. The memory measure for compact covers its final training and evaluation phase. Expanded memory covers decoding alone. These are separate measurements, collected across more than one GPU model. The CSV identifies the GPU, CPU allocation, timing scope and memory scope for each row. It includes p50, p90, p95, p99, worst request, throughput and real-time factor. RTF uses each recording’s original frame count multiplied by 20 ms.

![Measured latency, host RAM and owned VRAM against each decoder’s WER](figures/input_matrix_v5_performance.png)

The frozen official model’s earlier complete feature-to-expanded-text benchmark reached 309 ms p95 and 12.66% tuning WER. [Full-pipeline benchmark](phone_robustness.md)
