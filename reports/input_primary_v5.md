# Input context at the 80 ms GRU clock

The longer patch and learned input transform helped the earlier 40 ms GRU. Their gains did not transfer to this matched 80 ms comparison. The trained 14-bin control made **1,081 word errors**. The proposed 20-bin combination with Gaussian smoothing made **1,158**, an increase of 1.28 percentage points (paired 95% interval, 0.67 to 1.86 points). Its phoneme errors increased from 2,772 to 2,953. All 13 trained conditions saw the same 2,048 official training presentations and scored the same 926 tuning recordings. These comparisons use one training seed and a development split that has already informed the project.

![Word and phoneme error changes with paired intervals](figures/input_primary_v5.png)

| Input to the 80 ms GRU | PER | Compact WER |
|---|---:|---:|
| Frozen official 14-bin checkpoint | 10.00% | 17.72% |
| Trained 14-bin control | 10.39% | 17.92% |
| 20 bins, original transform and softsign | 10.82% | 18.53% |
| 14 bins, learned transform and activation | 10.95% | 18.51% |
| 20 bins, learned transform and activation | 11.07% | 19.19% |
| 25 bins, learned transform and activation | 12.03% | 20.30% |
| 30 bins, original transform and softsign | 12.55% | 20.47% |
| 30 bins, learned transform and activation | 12.10% | 20.34% |

Every longer patch here is interpolated into the same 14 pretrained input positions. A long patch changes both the observation span and the effective spacing between those positions. The native 20-bin projection follow-up starts from the same mapping and lets the model learn the larger input matrix directly.

The first valid prediction uses 22 released bins with the 14-bin patch and 28 with the 20-bin patch. That is 440 ms versus 560 ms of input at 20 ms per bin. Both configurations then update the recurrent state every 80 ms. These input windows describe how much data must arrive. They exclude execution time and word finalization.

## Adaptive filtering on the 20-bin learned front end

| Smoother | Phone errors / 26,680 | Word errors / 6,033 | WER |
|---|---:|---:|---:|
| Official Gaussian | 2,953 | 1,158 | 19.19% |
| Centered five-bin average | 2,871 | 1,125 | 18.65% |
| Hann | 2,971 | 1,132 | 18.76% |
| Static filter bank | 2,938 | 1,125 | 18.65% |
| Activity-adaptive bank | 2,925 | 1,131 | 18.75% |
| FFT-adaptive bank | 2,932 | 1,133 | 18.78% |
| Raw plus Gaussian, learned residual | 2,913 | 1,091 | **18.08%** |

The raw residual saved 67 word edits relative to the otherwise matching Gaussian condition (paired interval, 0.63 to 1.55 points lower). Against the trained 14-bin control it made ten more word errors, with an interval from 0.60 points lower to 0.91 higher. The static bank made six fewer errors than the activity-adaptive bank and eight fewer than the FFT bank. This batch gives no advantage to an input-dependent controller over fixed learned coefficients. The short FFT measures variation in the released feature stream. The comparison does not measure additional neural acquisition bandwidth.

## The same emissions with the expanded word decoder

All thirteen models were decoded again with the fixed expanded CTC and DistilGPT2 rule. No encoder was rerun and all 926 predictions were saved for each model. The frozen official checkpoint remains the strongest at 764 word errors (12.66%). The trained 14-bin model made 810 (13.43%), the 20-bin learned Gaussian made 884 (14.65%), and the raw residual made 865 (14.34%). The five-bin mean made 858 (14.22%), so the smoothing order changes with the word decoder. The two longest learned-input patches reached 15.90% and 16.38% expanded WER.

![Compact and expanded word error for the same encoder outputs](figures/input_decoders_v5.png)

The expanded passes timed cached-logit reads, word search and rescoring on A100 40 GB GPUs. P95 ranged from 277 to 349 ms across the thirteen passes. Peak job host memory ranged from 1.7 to 2.3 GB. These numbers exclude feature loading and encoder inference. [Expanded counts and timing](input_decoders_v5.json)

## Blank calibration at 40 and 80 ms

We changed the blank logit on cached emissions from the trained 14-bin controls. Everything else in the compact decoder stayed fixed. A negative offset makes blank less likely, so the decoder can retain more short phone events.

| Blank offset (natural log) | 40 ms WER | 40 ms phone deletions | 80 ms WER | 80 ms phone deletions |
|---:|---:|---:|---:|---:|
| −0.50 | 24.91% | 712 | 17.93% | 575 |
| −0.25 | **24.81%** | 734 | 17.97% | 586 |
| 0 | 24.96% | 761 | **17.92%** | 595 |
| +0.25 | 24.96% | 787 | 18.07% | 600 |
| +0.50 | 25.18% | 809 | 18.03% | 617 |

Without adjustment, the 40 ms model made 845 more phone edits than the 80 ms control. Substitutions account for 465 of those edits, insertions for 214, and deletions for 166. At 40 ms, −0.25 recovered 27 phone deletions but saved only three phone edits overall and nine word edits. At 80 ms, neither negative offset improved WER. The run saved all 9,260 predictions before a report-formatting error caused a nonzero Slurm exit. We verified the ten files and recovered the report from their saved metrics. [Blank sweep counts](blank_calibration_v5.json)

## A learned ranker on the fixed candidate lists

The original expanded decoder still chose texts with 764 word errors on the 926 tuning trials. The learned residual made 1,236 errors on exactly the same candidates, raising WER from 12.66% to 20.49%. It helped 26 trials and harmed 394. The paired increase was 7.82 percentage points (95% interval, 6.74 to 8.88). The best available candidate per trial would make 574 errors, so this failure came from candidate selection.

The same problem appeared on the fitting set. The frozen rule made one word error across the 256 official-training trials, which the parent encoder had seen during training. The fitted rule made 192. The soft training targets assigned probability to candidates with errors even when the original rule already selected the minimum-edit candidate. This fit degraded the decision rule on both sets. [Training replay, tuning counts and resources](input_ranker_v5.json)

## First timing-matrix results

These four completed geometry cells use a 10 ms held grid and stride 1. The input repeats each released 20 ms bin twice. The encoder updates every 10 ms but sees a fresh neural measurement only every 20 ms. Each cell completed 2,048 updates and saved all 926 compact predictions.

| Patch bins | Phone errors | PER | Word errors | Compact WER |
|---:|---:|---:|---:|---:|
| 8 | 10,138 | 38.00% | 3,373 | 55.91% |
| 9 | 10,114 | 37.91% | 3,291 | 54.55% |
| 10 | 9,965 | 37.35% | 3,354 | 55.59% |
| 11 | 9,857 | 36.95% | 3,264 | 54.10% |

The 11-bin patch made 109 fewer word edits than the 8-bin patch in this early slice. These four cells vary patch width at one very fast update interval. The native 20 ms grid and the other strides are needed to separate the effects of patch duration and recurrent cadence.

## Evidence and run status

Training used A100 40 GB GPUs and four CPU cores per task. Peak whole-job host memory including file cache was 10.65 GB across the primary array. The 13 conditions saved 12,038 predictions and 13 checkpoints. The paired intervals resample session/block units 2,000 times and are descriptive across this set of comparisons.

On each model’s own compact inference pass, feature-read-to-text p95 was 105 ms for the 14-bin trained control, 105 ms for the 20-bin learned Gaussian and 104 ms for the raw residual. These single passes include GPU transfer, smoothing, neural inference and word search. They exclude scoring and disk writes and do not constitute a three-pass timing comparison. [Counts, provenance and resources](input_primary_v5.json) · [Research registration and remaining matrix](../docs/INPUT_MATRIX_V5.md) · [Current jobs](../docs/STATE.md)
