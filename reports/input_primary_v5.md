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

## Evidence and run status

Training used A100 40 GB GPUs and four CPU cores per task. Peak whole-job host memory including file cache was 10.65 GB across the primary array. The 13 conditions saved 12,038 predictions and 13 checkpoints. The paired intervals resample session/block units 2,000 times and are descriptive across this set of comparisons. Timing in the aggregate comes from each condition's own inference pass. [Counts, provenance and resources](input_primary_v5.json) · [Research registration and remaining matrix](../docs/INPUT_MATRIX_V5.md) · [Current jobs](../docs/STATE.md)
