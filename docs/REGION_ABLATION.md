# Which T15 inputs does the frozen GRU rely on?

The screen uses the official T15 checkpoint and all 926 frozen `dev_tune` trials. Every condition applies the same nine-bin valid Gaussian, 14-bin patch, 80 ms recurrent cadence, and checkpoint. Masks replace the released standardized values with zero before smoothing and the checkpoint's session-specific affine transform. Removing an input therefore means replacing it with its normalization center.

The source describes eight consecutive 64-column blocks. In zero-based, half-open coordinates the threshold-crossing blocks are v6v [0,64), area 4 [64,128), area 55b [128,192), and d6v [192,256). The spike-band-power blocks follow in the same order at offset 256. The source's written endpoints mix indexing conventions, so the interpretation uses the stated array size and consecutive block order. [Organizer's feature layout](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text/blob/main/README.md#data)

The 19 conditions include the intact input, four whole arrays, two whole modalities, eight array-by-modality blocks, and four mixed-array masks. Each mixed mask removes both measurements of 64 electrodes, 16 per array. The four masks partition the electrodes and use seed 20261129. Their range helps distinguish removing 64 electrodes from removing one particular array. The two global modality masks remove 256 features apiece and should be compared to each other. Each array-by-modality mask removes 64 features.

The primary readout is the change in corpus PER from intact. Secondary readouts are compact and expanded corpus WER, error counts and job-scoped resources. Compact uses repaired beam-50 Flashlight and training-only KenLM with natural-log weight 1. The V6 compact screen used weight 2, so compare compact WER against this screen's own intact replay. Expanded uses the fixed alignment-based candidate pipeline and DistilGPT2. Predictions and logits are written to private scratch. The scoring program checks the frozen membership, and the expanded decoder checks the cached logits against their recorded hashes. Compact timing covers feature read through text. Expanded timing covers cached logits through text.

This is a frozen-model perturbation study. A rise in error means that the trained pipeline used the masked input in this setting. The inference does not establish a unique function for an array or quantify information recoverable by a retrained encoder. Zeroing a large block also changes the joint input distribution. Prior T15 work already reported whole-array ablation, and FETTUCCINE reported spatial gradients and channel ablation. This comparison adds the frozen GRU's per-modality interventions and the downstream decoder response. [T15 voice-synthesis study](https://doi.org/10.1038/s41586-025-09127-3) · [FETTUCCINE](https://arxiv.org/abs/2611.18561)

## Follow-up comparisons

For a region-aware encoder, retain the frozen Gaussian path and let eight small branches read the original array-by-modality blocks before session mixing. Fuse the branch states through a zero-initialized residual projection into the existing 80 ms GRU feature stream. The controls are the unchanged model, a same-size residual with fixed shuffled electrode groups, and a residual with no region grouping. Fix the word decoder and include evaluation with and without whole-array dropout. This would test whether explicit grouping helps the model learn more from the available measurements. Removing a weakly used array would be a different experiment and would require a retrained missing-array control.

Temporal occlusion should use equal-duration control windows, soft or cross-fitted alignments and a separate label for the model's estimated phoneme time. The release supplies phone targets and 20 ms neural features. It does not supply measured tongue motion, acoustic onsets or a verified speaking-strategy label for each block. The cited experiments on other participants and recording modalities motivate hypotheses about shared articulatory structure. For this dataset, place, manner and voicing would be label-derived targets.

V2 already tested the joint-diphone objective on T15 with a separate blank, probability marginalization, a warm start that preserved the monophone posterior, and a 1,024-update matched control. The frozen-backbone diphone arm increased exploratory reporting WER by 2.70 percentage points. If revisiting the objective, test a different adaptation policy or pair construction explicitly. An articulatory objective can first be measured independently, with confusion-level changes and fixed word decoding. [Local V2 comparison](../reports/continuation.md#alternative-encoder-objectives) · [DCoND paper](https://arxiv.org/abs/2411.10657)

An ASR branch should be a separate comparison. FETTUCCINE feeds a neural adapter into Whisper's encoder embedding space, warms up the adapter, then uses encoder LoRA. Its results depend on search and evaluation set. The paper describes its training recipe, with the full training code withheld at publication, so a new implementation should be labeled a reimplementation. [FETTUCCINE paper](https://arxiv.org/abs/2611.18561)

## Reproduction on Gilbreth

Use a new private scratch campaign with the current source staged as `$BTT_RATE_CAMPAIGN/source` and the existing asset layout from [the Gilbreth runbook](GILBRETH.md). Check the live account, partition and resource availability before submission. The array index uses the order in `btt25.region_ablation.conditions()`.

```bash
export BTT_RATE_CAMPAIGN="$RCAC_SCRATCH/btt-25-cw/v7-regions-20261129"
mkdir -p "$BTT_RATE_CAMPAIGN/slurm"
sbatch -A ieee-smcs -q standby -p a10,a100-80gb,a100-40gb \
  --gpus-per-node=1 --cpus-per-task=4 --mem=11000M --time=00:30:00 \
  --signal=B:USR1@120 --array=0-18%4 --output="$BTT_RATE_CAMPAIGN/slurm/%A_%a.log" \
  "$BTT_RATE_CAMPAIGN/source/hpc/gilbreth_region_ablation.sh"
```

Run `hpc/gilbreth_region_analysis.sh --require-complete` inside a separate allocation once Slurm reports all conditions completed. The renderer checks that the saved phone sequences and corpus counts match across decoders. The analysis counts alignments for predefined voicing and place contrasts and resamples paired sessions for PER and both WER deltas. Use `scripts/render_region_ablation.py` with Matplotlib to generate the figure.

Run `hpc/gilbreth_region_saliency.sh` inside a separate GPU allocation to collect gradients for the same tuning split. The model stays frozen. Each feasible trial contributes the mean absolute CTC gradient and absolute gradient times input, per feature, averaged over its raw frames. The report records excluded CTC-infeasible trials. Gradient and masking results address different interventions, and agreement between them would support a model-dependence interpretation.
