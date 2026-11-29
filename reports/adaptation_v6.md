# GRU adaptation and input representations

V6 compares which GRU layers to train, what to add to the input, and how to adjust the gates at faster update intervals. The main arms reuse the official checkpoint, released 20 ms features, and the original 14-bin patch. All 20 conditions completed with both decoders, saving 37,040 predictions. The scores use the same 926 tuning trials, with 6,033 reference words and 26,680 reference phones.

[Study design and commands](../docs/ADAPTATION_V6.md) · [4,096-update CSV](adaptation_v6.csv) · [2,048-update CSV](adaptation_v6_2048.csv) · [Run coverage and provenance](adaptation_v6_coverage.json)

![Compact WER, expanded WER and PER for the training, input branch and cadence controls](figures/adaptation_v6.png)

## Training the official architecture

| Model or training policy | Updates | PER | Compact WER | Expanded WER |
|---|---:|---:|---:|---:|
| Frozen official checkpoint, earlier benchmark | 0 | **10.00%** | **17.72%** | **12.66%** |
| Upper layers only | 2,048 | 10.46% | 18.48% | 13.74% |
| Upper layers only | 4,096 | 10.49% | 17.98% | 13.54% |
| First recurrent layer only | 4,096 | 10.33% | 18.02% | 13.74% |
| All recurrent layers | 2,048 | 10.33% | 17.93% | 13.67% |
| All recurrent layers | 4,096 | 11.27% | 19.09% | 14.57% |
| All recurrent layers with distillation | 4,096 | 10.41% | 18.40% | 13.23% |

Doubling the number of updates had different effects on the two controls. Upper-layer tuning made 12 fewer expanded word edits. Plain all-layer tuning made 54 more. Adding the frozen teacher to the same 4,096-update all-layer policy recovered 81 word edits and 230 phone edits. The expanded WER improvement was 1.34 percentage points, with a session-resampled 95% interval of 0.51 to 2.17 points. The frozen checkpoint's earlier 764-edit result remained ahead of distillation's 798.

## 80 ms input branches

| Front end | Trainable backbone | PER | Compact WER | Expanded WER |
|---|---|---:|---:|---:|
| Official Gaussian | First layer | 10.33% | 18.02% | 13.74% |
| Raw-feature residual | Frozen | **10.24%** | **17.82%** | **13.24%** |
| Raw-feature residual | First layer | 10.54% | 18.05% | 13.81% |
| Five-bin moving average | First layer | 10.41% | 17.98% | 13.64% |
| Quadrature wavelets | Frozen | 10.29% | 18.20% | 13.76% |
| Quadrature wavelets | First layer | 10.37% | 17.85% | 13.54% |
| Raw residual and wavelets | First layer | 10.48% | 18.22% | 13.97% |
| Adaptive state filter | First layer | 10.43% | 18.07% | 13.64% |

The direct wavelet branch made 12 fewer expanded word edits than the first-layer Gaussian control, a reduction of 0.20 points (session-resampled interval −0.32 to +0.76 points of improvement). The wavelet model also made 10 more phone edits. Using raw and wavelet features together raised expanded WER to 13.97%. The frozen raw arm gave the lowest PER among these input branches. Its extra weights were trained at a different rate from the first-layer arm, so the two rows compare adaptation policies.

## Applying elapsed time to every recurrent update

| GRU update interval | Gate | PER | Compact WER | Expanded WER | Feature-to-compact p95 |
|---:|---|---:|---:|---:|---:|
| 40 ms | Ordinary | 12.22% | 21.47% | **15.91%** | 150 ms |
| 40 ms | Bias initialization | **11.75%** | 21.63% | 16.28% | 169 ms |
| 40 ms | Elapsed-time gate | 11.77% | 22.94% | 16.48% | 215 ms |
| 60 ms | Ordinary | 11.56% | 20.21% | 15.35% | 119 ms |
| 60 ms | Bias initialization | **10.99%** | 18.95% | **14.37%** | 115 ms |
| 60 ms | Elapsed-time gate | 11.15% | 20.04% | 14.62% | 288 ms |
| 80 ms | Ordinary | 11.27% | 19.09% | 14.57% | 98 ms |
| 80 ms | Elapsed-time gate | 11.21% | 19.19% | 15.22% | 121 ms |

At 40 ms the elapsed-time gate lowered PER by 0.45 points against the ordinary gate and increased expanded WER by 0.56 points. At 60 ms it lowered PER by 0.42 points and expanded WER by 0.73 points against the ordinary gate. The bias-initialized 60 ms run made 15 fewer word edits than the elapsed-time run. Both differences against the bias-initialized controls had paired intervals spanning zero. The custom recurrent loop had higher observed feature-to-compact p95 at all three intervals. The 60 ms runs used different GPU models.

Paired word intervals use 10,000 resamples of whole trials and whole sessions. They describe variation on one participant's tuning set with a single training seed and have no multiple-comparison adjustment. [Expanded paired comparisons](adaptation_v6_paired_expanded.json) · [Compact paired comparisons](adaptation_v6_paired_compact.csv)

## Measurements

Compact p95 measures a request from released features through word search. Expanded p95 measures a request from cached emissions to final text. Compact memory is the peak of the final training and compact evaluation phase. Expanded memory covers word decoding. Raw cgroup memory peaked at 10.69 GB for the final training and compact phase and 2.52 GB for the expanded phase. The CSVs record accounted host bytes and separate owned-process GPU telemetry. Each row identifies the GPU and includes p50 through p99, the worst request, throughput, real-time factor and prediction digest.

The official model's archived feature-to-expanded-text result was 309 ms p95 on an A100 80 GB PCIe. The expanded times in V6 start later in the pipeline. [Archived feature-to-text measurement](phone_robustness.md)
