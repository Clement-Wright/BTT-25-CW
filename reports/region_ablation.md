# What changes when we mask T15 inputs?

We ran the official frozen GRU on the same 926 `dev_tune` trials across 19 input conditions and saved 35,188 predictions across two decoders. Masking 55b or ventral 6v caused the largest increase in phone and word errors among the four arrays. We replaced the released z-scores by zero for the selected electrodes before the pretrained session transform could mix any channels. [Protocol and feature layout](../docs/REGION_ABLATION.md)

![Change in phone error and both word error rates across whole-array, modality and mixed-electrode masks](figures/region_ablation.png)

| Input masked | PER | Compact WER | Expanded WER | Expanded WER change, 95% session interval |
| --- | ---: | ---: | ---: | ---: |
| None | 10.00% | 21.22% | 12.80% | — |
| 55b | 28.40% | 47.36% | 40.61% | +27.81 pp [25.30, 30.45] |
| Ventral 6v | 25.34% | 44.42% | 36.37% | +23.57 pp [20.71, 26.60] |
| Area 4 | 16.19% | 30.96% | 22.23% | +9.43 pp [7.94, 10.95] |
| Dorsal 6v | 11.05% | 22.86% | 14.14% | +1.34 pp [0.48, 2.19] |

Both word decoders scored 6,033 reference words per condition, and both used exactly the same greedy sequences for PER over 26,680 reference phones. Intervals resample 33 sessions with replacement and recompute the paired corpus difference. This screen uses one participant and the development split. Its compact decoder used KenLM weight 1, whereas V6 used weight 2. The intact expanded run made 772 edits. V4 previously measured 764 using its archived run, still the project's lowest measured tuning WER.

The four mixed masks also removed both modalities at 64 electrodes, with 16 electrodes drawn from each array. Those controls gave 14.83–18.00% PER and 20.29–24.76% expanded WER. The entire range fell between the low end of the whole-array screen (dorsal 6v) and the two regions with the largest losses. The same number of removed electrodes can have very different effects depending on where they are drawn from.

The substitutions between eight matched voiced/unvoiced pairs rose from 285/7,513 reference phones with the intact input to 460/7,513 when ventral 6v was masked. Masking 55b caused the largest overall rise in PER and increased consonant substitutions or deletions from 1,325 to 4,563 out of 12,508 consonants. A fall in a particular substitution can still occur when the overall error rate rises, because the decoder can substitute another phone or delete that phone entirely. These alignments describe how the checkpoint's predictions change. They are insufficient to assign a speech function to an array.

## Which measurement mattered more?

Masking all spike-band-power features left threshold crossings available and raised PER to **29.97%** and expanded WER to **43.01%**. Masking threshold crossings left spike-band power available and raised PER to **12.48%** and expanded WER to **16.76%**. Both interventions replaced 256 channels. The difference measures the frozen checkpoint's use of those modalities under this particular replacement.

In 55b alone, expanded WER was 14.67% when threshold crossings were masked and 23.82% when spike-band power was masked. Masking both produced 40.61% WER. The joint effect was larger than the sum of the two separate changes from 12.80%. This makes the intact joint input a better starting point for a regional encoder than selecting one feature type from each array based on a single mask.

Input gradients put 54.0% of the absolute gradient on spike-band power and 46.0% on threshold crossings. They attributed 27.9% of the total to ventral 6v, 26.9% to 55b, 25.0% to area 4 and 20.2% to dorsal 6v. The large-mask error ordering placed 55b ahead of ventral 6v, and the gradient shares showed a narrower spread than the mask results. A small change near the recorded input and replacing a whole group with its normalization center are different interventions. All 926 trials passed the CTC length check in the gradient study. [Gradient aggregates](region_ablation_saliency.json)

## Runtime and memory

The intact A10 run took 121 ms p95 from released features to compact text. The expanded decoder took 225 ms p95 from cached logits to text. The corresponding peak host charges were 2.97 and 4.02 GB, and the sampled peak owned GPU memory was 1,316 and 762 MiB. Across the 19 conditions, compact p95 was 95–124 ms and cached expanded p95 was 218–262 ms. Timing and resource rows include hardware identity because jobs ran on A100 80 GB PCIe or A10 GPUs. Host charges include the job's file cache. These are observed stage timings across jobs and do not measure a speedup from masking.

The independent A100 compact replay matched the total phone and word errors. The original saliency job stopped before saving its first gradient because the tensor still required gradients. Its corrected rerun completed all 926 trials, with 2.99 GB peak host charge and 2,114 MiB of sampled peak GPU memory.

[Full counts, latency and memory](region_ablation.csv) · [Paired session intervals](region_ablation_intervals.csv) · [Phone contrasts](region_ablation_phones.csv)
