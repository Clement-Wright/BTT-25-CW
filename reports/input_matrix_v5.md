# Timing matrix and smoothing comparisons

All 135 configurations finished on Gilbreth, with 926 saved predictions per decoder for each configuration. The matrix varies ten patch widths and four recurrent strides at each of three input grids. The 120 geometry cells and 15 additional front-end and clock conditions each trained for 2,048 matched updates. The 10 ms grid holds each original 20 ms bin twice. The 40 ms grid averages adjacent original bins. Only the 20 ms grid uses the released features at their original resolution. All comparisons use the same `dev_tune` trials and one training seed.

[Per-configuration measurements and coverage](input_matrix_v5.csv) · [Verified endpoint list](input_matrix_v5_coverage.json) · [Run commands](../docs/INPUT_MATRIX_V5.md)

## Both decoders on the timing grid

The compact decoder uses repaired Flashlight with the training KenLM. Expanded decoding uses the same emissions with a fixed candidate expansion and DistilGPT2 alignment-scoring rule. Expanded decoding reduced WER in all 135 conditions, with a median reduction of 4.97 percentage points. Both decoders have the same greedy PER within each condition.

![Compact and expanded WER by input grid, patch width and recurrent interval](figures/input_matrix_v5_decoders.png)

![Greedy PER by input grid, patch width and recurrent interval](figures/input_matrix_v5_per.png)

The 80 ms recurrent interval gave the lowest trained WER with both decoders. The compact winner averaged adjacent bins and used an eight-bin patch. It also had the lowest trained PER. The expanded winner used the original 20 ms features and a 14-bin patch. The best held-grid condition reached 18.05% expanded WER at a 40 ms recurrent interval.

| Condition | GRU interval | PER | Compact WER | Expanded WER | p95 compact / expanded | Peak host RAM compact / expanded | Peak owned VRAM compact / expanded |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20 ms native, 14 bins, stride 4 | 80 ms | 10.39% | 17.92% | **13.43%** | 105 / 321 ms | 9.78 / 1.71 GB | 2.35 / 0.90 GiB |
| 40 ms averaged, 8 bins, stride 2 | 80 ms | **10.31%** | **17.65%** | 13.63% | 93 / 233 ms | 10.45 / 1.86 GB | 2.20 / 0.96 GiB |
| 10 ms held, 21 bins, stride 4 | 40 ms | 13.74% | 24.91% | 18.05% | 240 / 410 ms | 3.40 / 3.21 GB | 2.39 / 1.01 GiB |

The averaged-bin winner made 16 fewer compact word edits and 12 more expanded word edits than the trained 14-bin control. Its compact WER difference was −0.27 points (paired 95% interval −0.85 to +0.32). With the same 320 ms patch and 80 ms recurrent interval, the averaged 8-bin condition had lower PER than the native 16-bin condition by 0.31 points (−0.52 to −0.12). That comparison tests averaging the released features.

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

The widened input matrix made 27 more expanded word edits than the interpolated 20-bin Gaussian model. The Morlet residual scored 14.75% expanded WER, compared with 14.22% for the five-bin average and 14.34% for the raw residual. The event head decoded all trials with both decoders. Expanded scoring reduced its word substitutions from 4,803 to 1,995 with 14.43% PER in both runs. Against the unchanged 14-bin timing controls, the clock-adjusted gates reduced expanded WER from 18.50% to 16.86% at 40 ms and from 14.50% to 13.86% at 60 ms. The trained 80 ms control still made fewer word edits at 810, compared with 836 for the clock-adjusted 60 ms model.

![Phoneme and word errors for each 20-bin smoother](figures/input_matrix_v5_smoothers.png)

At 80 ms, widening the original front end from 14 to 20 bins added 0.61 points of compact WER. Widening it to 30 bins added 2.55 points (paired 95% interval 1.75 to 3.37). Within the learned 20-bin family, the raw residual lowered compact WER by 1.11 points relative to its Gaussian control (−1.73 to −0.53). The intervals for the activity, FFT and Morlet variants each spanned zero. The separate 40 ms gate initialization reduced PER by 1.79 points (−2.16 to −1.43) against the unadjusted 40 ms model. Its compact WER difference was −0.70 points (−1.71 to +0.31).

The paired intervals use 10,000 resamples of the same 926 tuning trials. Each resample sums its edits and reference lengths before taking their ratio. These exploratory intervals are unadjusted for multiple comparisons and cover variation across trials for one trained seed. [Compact decoder paired contrasts](input_matrix_v5_compact_contrasts.csv)

## Speed and memory scope

Compact latency covers feature read, transfer, preprocessing, encoder inference and word search. Expanded latency covers cached-logit read, candidate search, DistilGPT2 and selection. Both use one completed request per trial. The memory measure for compact covers its final training and evaluation phase. Expanded memory covers decoding alone. The largest raw job cgroup peaks were 10.87 GB and 3.39 GB, respectively. Jobs used four CPU cores and several GPU models. The CSV identifies the hardware and includes p50, p90, p95, p99, worst request, throughput and real-time factor. RTF uses each recording’s original frame count multiplied by 20 ms.

![Measured latency, host RAM and owned VRAM against each decoder’s WER](figures/input_matrix_v5_performance.png)

The frozen official model’s earlier complete feature-to-expanded-text benchmark reached 309 ms p95 and 12.66% tuning WER. [Full-pipeline benchmark](phone_robustness.md)
