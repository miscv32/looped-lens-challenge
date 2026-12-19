# Patch interpretation

For a quick comparison, run `./train patch-pilot`. It samples 16 complete
batches from shard 0 (150 training, 22 validation and 20 test images),
keeps all 48 visits and writes results under `data/v1/pilot/`. Use it to
check whether common labels beat the frequency baseline and which ranges
of visits look promising. Rare labels may be missing and small differences
between visits are noisy. The full run reuses those batches and preserves
the split assignments. Each run builds its own training vocabulary.

## Visit 0 on 768 images

Run `./train patch-zero` from the repository root. It keeps the pilot and
adds 288 images each from shards 4 and 8. Of 12,288 patches, 608 images
supply training patches, 75 supply validation patches and 85 supply test
patches. The test set includes the pilot holdout. The collector reuses
full-visit batches, then saves only the input to layer 0 for each new batch
and stops the trace. Repeat the command to resume. The 48 new batches
require about 41 MiB for activations, plus downloads and image preprocessing.

Object and attribute heads use ridge. Colour candidates are ridge, binary
ridge with equal total weight on each colour's positives and negatives,
nine linear blends with 10% through 90% balanced weight, and ridge on both
signed and absolute centered features. Highest validation micro-recall at
four guesses wins. Blends combine weights and biases before export and
use one linear map at inference. Macro-recall averages recall over labels
present in the split. The test report includes the frequency baseline and
the visit-0 norm gate. Full routing needs visit 42, which this run skips.

See `data/v1/zero-442/metrics.json` and `data/v1/zero-442/patch-v1.safetensors`.
The bundle shares the same visit-0 predictors across all five submission
visits. To deploy this variant use `experiments/patch/data/v1/zero-442/patch-v1.safetensors`
as the local path in the upload command below. Keep the remote filename unchanged.

## Full experiment

Run `./train patch-probe` from the repository root. It downloads shards 0, 4 and 8
of [ADE20K](https://huggingface.co/datasets/1aurent/ADE20K/tree/bbf21e2662a83fa741b7daac9cfd5a074b1b1056),
samples 512 images per shard, then collects 128 NDIF batches of 12 images.
Repeat the command to reuse saved batches. Allow about 5.1 GiB for activations
plus the dataset downloads and resized images. Fitting runs on CPU.

Each 160 × 160 image gives 16 row-major 40 × 40 patches. Half the inputs use
chat formatting. Image-level splits contain 1,200 training, 168 validation
and 168 test images. The vocabulary retains whole Inkling tokens seen on at
least ten training patches. Each patch can have several labels.

* Objects come from the top-level semantic mask with at least 15% coverage.
  We take the first single-token synonym for each class.
* Colours are the two most common HSV bins covering at least 20% each.
* Attributes include selected ADE instance properties plus approximate
  brightness and texture from luminance and local contrast. Missing annotations
  count as negatives. Colour and texture labels are heuristics.

For every visit from 0 through 47 we normalize h, subtract its training mean,
normalize again and fit multi-output ridge with penalty 1 and a free intercept.
See `data/v1/metrics.json` for validation micro-recall by visit against the
most frequent training labels, using four objects, four colours and two
attributes. Recall only covers in-vocabulary positives. These are patch
metrics, not competition scores.

The submission keeps visits 43–47 for compatibility with Franken and task-v1.
At each call, the best validation source per family is selected from the
current h and the visible block states (visits 0, 30, 36 and 42). The report
includes test recall and recall counting rejected patches as misses.
The visual head of task-v1 detects image context. A visit-0 norm below 25
distinguishes patches from text in that context. This empirical cutoff was
chosen from the cached router examples and may shift on new inputs.

After reviewing results, publish only the fitted bundle for NDIF with
write access to the existing Hub repository.

```sh
.venv/bin/hf upload jadonm/inkling-jpp-benchmark-dev experiments/patch/data/v1/patch-v1.safetensors patch-v1.safetensors
```

The bundle includes task-v1's visual parameters. The numeric and semantic
paths both call the existing Franken lens. A patch read requires the published
file. Run practice and custom image questions before any submission.

## Four offline visual decoders

With the patch-zero cache, original PNGs, patch-zero bundle and cached
Franken projections available, run from the repository root.

```sh
for name in patch-mixup patch-quadratic patch-palette patch-auction; do
    ./train "$name" && ./benchmark "$name"
done
```

Each method uses only visit 0 for decoding, so repeating the same readout
across visits 43–47 adds no new evidence. Routing uses the registered
`task-v1` classifier and the existing patch norm threshold. The text
fallback is unchanged. The saved decoder files are for local experiments
and require corresponding inference code before use in a submission.

| Name | What changes |
|---|---|
| patch-mixup | A shared neural network learns from interpolated activations and multilabel targets. |
| patch-quadratic | Each label gets its own Gaussian density in 128 whitened dimensions. Validation selects covariance shrinkage. |
| patch-palette | A neural network predicts the fraction of pixels in each HSV bin. The original object and attribute heads stay fixed. |
| patch-auction | Logistic calibration fits score and training prevalence coefficients per family on validation patches. The highest ten scores share the entire budget. Validation is in-sample for this calibration. |

Training writes `data/v1/<name>/decoder.safetensors` and `metrics.json`.
See `../benchmark/output/<name>/score.json` under `patch` or open
`./benchmark --dashboard`. Pooled recall counts all in-vocabulary
positives across families. Macro recall weights present classes equally.
Changes from patch-zero use 5,000 paired bootstrap samples of whole test
images. Intervals are exploratory and do not adjust for comparing four
methods. Frequency baselines retain the original 4/4/2 budget even for
patch-auction. The weighted text score excludes these image results.
