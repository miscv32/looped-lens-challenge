# Fit a lens

For task classification, use `./train task-probe`. See the [task probe guide](../router/README.md).

Run these commands from the repository root with NDIF credentials.
Use a new name to change the settings. Repeating a name reads saved results.

## Shared supervised lens

```sh
./train sft-quick
./benchmark sft-quick
./train sft --steps 100
./benchmark sft
./train sft-medium
./benchmark sft-medium
./train sft-large --steps 2000
./benchmark sft-large
```

Each training command refits from scratch and replaces that preset's checkpoint.
Defaults are 150 steps for sft-quick and 500 otherwise, `--width 256`, `--lr 0.001` and `--seed 42`.
One MLP sees four RMS-normalized block states, the normalized current state and
a learned visit embedding for 43–47. Each step samples 64 text examples and
64 patches with replacement, a random visit and one valid label per example.
The MLP adds a residual to the normalized state before Inkling's frozen final
norm and LM head. Training uses full-vocabulary cross-entropy on an NDIF GPU.
There is no local training fallback.

The launcher uses your NDIF credentials and a Hugging Face login with write
access. It creates or reuses the private dataset `<username>/inkling-sft-cache`.
Only training activations, token labels and indexing tensors are uploaded.
Files persist under their SHA-256 digest. NDIF reads the cache via a temporary
signed URL. If it expires in the queue, rerun the same command to refresh it.
The optimizer and all updates stay inside one remote session. A successful job
returns the MLP and visit embedding to `output/<preset>/lens.safetensors`.
Benchmarking stays local and uses the official Inkling final norm and head
(922 MB cached once). The competition entry stays unchanged.

- **sft-quick** selects eight 32-prompt batches from medium and reuses the
  cached pilot images (2,400 training patches). All 256 text prompts are
  independent of evaluation. Compare the 152 held-out text questions with
  the late logit lens and check recall on the same 320 test patches as sft.
  All eight new batches carry forward to medium and large.
- **sft** reuses the full-visit ADE20K pilot and the text development cache.
  Its 259 training questions also appear in the 500-question benchmark.
  Use the separate held-out score for association, poetry and wrong intermediates.
- **sft-medium** selects 48 whole text batches (1,536 examples) from the large
  split, favoring diverse labels within each source. It uses 384 images
  (4,944 training patches). With the pilot cached, 16 more image batches and
  48 text batches need NDIF. The large run reuses these batches.
- **sft-large** uses the 1,536-image ADE20K selection and 8,192 independent
  text prompts from WorkspaceBench, generated arithmetic and chains, and
  single-token SQuAD answers. It excludes benchmark and practice prompts.
  The first run collects missing states on NDIF. Reruns reuse the batches
  under `experiments/dataset/generated/sft/states`.

The manifests are built automatically if missing. To regenerate all presets run
`.venv/bin/python -m experiments.dataset.sft` with the local benchmark,
practice, WSB banks and ADE20K labels and PNGs available. The benchmark reports
micro recall over all labelled test patches and visits separately from the
legacy weighted text score. Whole images stay in one split. The validation
split is reserved. All presets exclude paired geography.

## J-lens

```sh
./train jlens-v1
./benchmark jlens-v1
```

Names starting with `jlens-` (or exactly `jlens`) select the [J-lens](https://jadonm.com/posts/lens-zoo.html#j-lens).
The default uses visits 43–47 and eight 128-token windows from the same
Pile-10k training split as the tuned lens. There is no optimizer or validation
loss. Compare scores in the benchmark dashboard.

Following [Anthropic’s estimator](https://github.com/anthropics/jacobian-lens/blob/main/jlens/fitting.py),
each matrix maps the running state entering a visit to Inkling’s final mix
before normalization. We sum derivatives over current and future target
positions, then average over source positions and windows. Both position
sets exclude the first 16 tokens and the final token. The benchmark applies
the matrix directly with zero bias, then uses Inkling’s normal decoder.

Use `--steps` for the number of windows and `--length` for tokens per window.
Each window needs one forward pass and 144 backward passes at the default
`--dim-batch 16` (2,304 output coordinates). Lower this batch size to
reduce GPU memory use at the cost of more backward passes.

### Parallel J-lens jobs

```sh
./train jlens-v6 --steps 8 --dim-batch 4 --windows-per-job 1 --jobs 2
./benchmark jlens-v6
```

This splits eight windows into eight independent NDIF sessions, with up to
two in flight. NDIF may queue them. Each session must still fit the memory
and time limits. Reduce `--dim-batch` for memory pressure. Increase
`--windows-per-job` if several windows fit comfortably within one session.

Either scheduling flag enables checkpoints. The other defaults to one.
Omit both for the original single session. Rerun the same command after
a failure. You can change `--jobs` without losing progress. Completed ranges
are cached under `output/.checkpoints/<name>/` by configuration and token
digest. Each five-visit checkpoint takes about 101 MiB. The final merge
weights each average by its window count, in order, with possible FP32
rounding differences. Checkpoints remain on disk after the merge.

### J-lens v3

Run `./benchmark jlens-v3` to reuse the saved `jlens-v2` weights and visits.
If you already trained a separate `jlens-v3`, its weights take precedence.
The benchmark requests the top 30 tokens per visit and keeps up to ten
distinct nonempty tokens after trimming whitespace and lowercasing for
comparison. It preserves the original spelling and rank of the first match.
The score card records the source run and decoding settings. As with other
benchmarks, repeating the command returns the saved result.

### Overnight v3 scaling

```sh
.venv/bin/python -u -m experiments.tuned.scale --hours 5.75
```

The runner verifies the original 50-window `jlens-v2` against the seed 0
Pile prefix, then adds 25 windows per job. It uses two concurrent slots
including evaluations. At 100, 200, 400, 800, 1600, 3200 and 6400 windows
and at the last completed prefix, it exports a lens and runs the v3
benchmark. Check the benchmark dashboard for scores. For example, use
`./benchmark jlens-v3-scale-400` to repeat a missed evaluation or
`./benchmark jlens-v3-scale-400-token-bias` to try the same bias as v3.

Rerunning gives a fresh time budget and resumes the rolling FP32 mean.
Each snapshot and the rolling checkpoint take about 101 MiB each. The
runner removes part files after committing them. Allow about 2 GiB free
plus room for temporary downloads. It stops launching jobs eight minutes
before the deadline. Slow jobs can miss the cutoff. Stopping a client
does not guarantee that its NDIF job stops. A failed benchmark leaves
its snapshot available. Three failed retries of a training part end the run.

### J++ Lens

Run `./train jpp-lens` in your terminal. Once it finishes, run
`./benchmark jpp-lens`. The [article](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace)
and [reference implementation](https://github.com/safety-research/jpp_lens)
describe the method.

This variant uses v3's visits 43–47 and the default v2 training data behind
v3 (50 Pile windows of length 128, seed 0). It needs a fresh fit because
the saved v3 maps lack per-position gradients. NDIF collects activations
for local clustering. Each visit uses eight
k-means clusters on 64 PCA coordinates of normalized, centered activations
from the same windows. All jobs share these assignments.
Computing the per-cluster Jacobians requires the Inkling backend
to call the SwiGLU activation module. Direct nnsight edits cancel RMS denominator
gradients, detach the gate sigmoid and halve both product gradients while
retaining Inkling's softcaps.

By default, `./train jpp-lens` runs up to two concurrent NDIF jobs of five
windows each, equivalent to `./train jpp-lens --jobs 2 --windows-per-job 5`.
Each job must fit the NDIF time budget. Reduce `--windows-per-job` if a job
times out. Changing only `--jobs` preserves all completed work. Rerunning
reuses exact window ranges under `output/.checkpoints/jpp-lens/`. Each
range saves 810 MiB of FP32 expert sums (about 7.9 GiB total by default).
Worker failures write a per-range `*.error.log` beside the checkpoints.
The merge divides by global cluster counts, including the final partial job.
NDIF then projects the development examples through the LM head in batches.
The signed weight search runs locally on CUDA when available or CPU otherwise,
with a checkpoint after each visit.

The signed weight search uses 32 generated two-hop mapping prompts, targeting
the intermediate color. These are separate from benchmark data. The reference
uses a broader development set and a separate clustering corpus. The saved
`run.json` includes cluster counts and coefficients in visit order.
Benchmarking masks tokens with no Unicode letter or digit before applying
v3's top-30 selection and deduplication.

### J++ fitted on local benchmark questions

Run `./train jpp-benchmark-dev` then `./benchmark jpp-benchmark-dev`.
The fit samples 100 local questions using the saved J++ seed. The original
family quotas are fixed in `benchmark_dev.py` so rescoring preserves the fit. Pairs
stay together. Targets must fit one token. The fit reuses cached benchmark
activations and J++ Jacobians. Only the expert projections need NDIF during
fitting. The benchmark now scores 80 of the 100 training questions because it skips paired geography.

### Franken-lens

`./train franken-lens` uses the same fit and output folder as
`./train jpp-benchmark-dev`. If that fit exists, skip straight to
`./benchmark franken-lens`. The [decoder](../benchmark/README.md#franken-lens)
needs no extra weights.

### J++ with a mixed development set

Run `./train jpp-mixed-dev` then `./benchmark jpp-mixed-dev`. This reuses
all saved J++ Jacobian checkpoints and fits only the signed coefficients.
It uses 16 prompts each for color mapping, geography, arithmetic, spelling,
ownership and sequence lookup. The target is the intermediate value.
NDIF collects states and projects expert outputs for 96 prompts. Local
weight fitting uses the original objective and caches each visit separately
by prompt and target digest. Benchmark decoding matches J++.

### J++ with cluster-frequency weights

Run `./benchmark jpp-frequency-weighted`. The first run averages the saved
J++ Jacobian sums over all source positions locally (about 8 GiB of reads
and 101 MiB of new weights by default). It requires the original checkpoints
and never launches training. Only benchmark decoding uses NDIF. The mask,
visits and deduplication match J++, so this isolates the signed mixing step.

### Reuse saved J-lens weights

Both corrections use the saved `jlens-v3` matrices, or `jlens-v2` if v3
has no training directory. Neither command recomputes Jacobians. Run either
command first. Both share the training states. Run them in sequence.

```bash
./train jlens-bias
./benchmark jlens-bias
./train jlens-freq
for pct in 10 25 50 75 100; do
    ./benchmark jlens-freq-$pct
done
```

To use another saved J-lens, specify the same source for both commands.

```bash
./train jlens-bias --source jlens-v5
./benchmark jlens-bias --source jlens-v5
```

The source sets the visits, token windows and position range. Explicit
sources other than v3 get separate benchmark names such as
`jlens-bias--jlens-v5`. The source directory stores the shared states in
`calibration-rows.safetensors` and the corrections in `calibration.safetensors`.
The commands check the weights and token hashes before reuse. With v3,
the first command collects states in one NDIF request (about 146 MiB on
disk). Frequency correction uses 155 additional decoder requests. It saves
each completed visit. Repeat the command to resume or reuse a completed run.

Both experiments use v3 token filtering. Each visit has
its own correction. `jlens-bias` adds `mean(target) - J @ mean(source)`
before normalization. `jlens-freq-25` subtracts 25% of each token's mean
training logit after softcapping and before ranking. The decoder receives
the means in FP16. The frequency experiments keep the original zero bias.

### J-lens layer selection

Each preset fits five matrices on the same eight 128-token windows with
seed 0. The benchmark uses v3 decoding for all three. Compare against
`./benchmark jlens-v1-dedup`, which uses the original eight-window v1 weights
at visits 43–47. V3 used 50 windows.

| Run | Visits | What the three visits before 44 and 45 test |
|---|---|---|
| jlens-v4 | 41 42 43 44 45 | Consecutive visits across the transition into the final block |
| jlens-v5 | 32 36 40 44 45 | Evenly spaced samples through the third loop pass |
| jlens-v6 | 17 29 41 44 45 | Inputs to physical layer 17 on all three passes |

Run from the repository root. Each training command creates a separate fit.
Explicit `--visits` overrides the preset.

```sh
for run in jlens-v4 jlens-v5 jlens-v6; do
  ./train "$run" && ./benchmark "$run" || break
done
```

### J-lens v7 · same-position Jacobian

```sh
./train jlens-v7-fast && ./benchmark jlens-v7-fast
./train jlens-v7 && ./benchmark jlens-v7
```

Both presets use visits 43–47, 128-token windows, seed 0, dimension batch
16 and v3 token deduplication. Compare the eight-window fast run with
`jlens-v1-dedup` and the 50-window run with `jlens-v3`. Both support
`--windows-per-job` and `--jobs`.

For each window, v7 differentiates the final pre-normalization state at
token 127 with respect to the input at token 127 for each visit. Earlier
tokens provide context. This samples one exact same-position Jacobian per
window. It changes both position sampling and the inclusion of cross-token
effects relative to v3. It uses the same 144 backward passes per window.

## Tuned lens

```sh
./train pile-v2
./benchmark pile-v2
.venv/bin/python -m experiments.benchmark.late
```

The last command rescores the saved logit lens on visits 43–47.
Both lenses read only the current state at the same visits.

The client removes duplicate documents from [Pile-10k](https://huggingface.co/datasets/NeelNanda/pile-10k)
and shuffles them with seed 0. It reserves 10% of documents for validation.
Each split packs continuous text with an end-of-sequence token between documents.

The default run uses 144 updates of 1,024 tokens and 12 validation chunks.
It minimizes the same mean KL from the full model to each student at every
token. Each visit learns a separate correction `x + W x + b` from zero.
The student applies the final norm, vocabulary projection and logit soft cap.
Nesterov SGD uses momentum 0.9 and linear learning rate decay from 0.1.
Gradient norm is limited to 1 per visit. Weight decay of 0.001 applies to
the correction and bias. Export adds the identity to W for the benchmark.

Under `output/<name>/`, `lens.safetensors` stores FP32 tensors named
`<visit>.weight` and `<visit>.bias` for torch.nn.functional.linear.
`run.json` stores settings, input digest, loss history and validation means.
Training rows contain one loss per visit. Validation rows contain the tuned
and original logit lens losses in pairs. Lower is better.

Keep runs small enough for one NDIF session. The client limits the combined
token count to 180,000 for request size. The default input uses 638,976 bytes before serialization.
Inkling reported a 600-second [job limit](https://nnsight.net/ndif/limits/).
If the job times out, reduce `--steps` to 96.
There are no intermediate checkpoints. Training does not publish weights or
change the submission.

## Benchmark

Run `./benchmark pile-v2` after training to score that run on 500 of the 600 cached
questions. See the [benchmark guide](../benchmark/README.md).

## Dashboard

Run `train --dashboard` to open the offline [training dashboard](output/index.html).
Each completed run refreshes it. Select a run name to inspect its JSON.
Tables group runs with matching input tokens and splits. Compare the same
visit across columns when runs use different visits. The percentage is
the reduction in validation KL relative to the logit lens.

## Concept rankers

From the repository root, with the cached benchmark and practice projections
and Pile-10k available, use the same name for both commands.

```sh
./train concept-grammar
./benchmark concept-grammar
.venv/bin/python -m experiments.tuned.concept_export concept-grammar
```

The first vocabulary build uses the system CMU pronunciation dictionary at
`/usr/share/pocketsphinx/model/en-us/cmudict-en-us.dict`. Chorus also needs
it for rhyme groups. Cached lexical features live under `output/.concept`.
All methods rerank only when the registered `task-v1` probe predicts
semantic. They retain the existing Franken numeric handling and token
filters. Evaluation covers text only. Image decoding stays separate.

| Experiment | Candidate evidence |
|---|---|
| concept-grammar | Logit gap, rank, visit, spelling, syllables and grammatical contexts counted on Pile-10k |
| concept-echo | Grammar plus support from other forms sharing case-folded spelling, approximate stem or prefix |
| concept-contrast | Echo plus visit-specific frequency of the token in training shortlists |
| concept-chorus | Echo plus sound agreement and lexical statistics of the leading 32 candidates |

Each network scores one projected token at a time. The loss maximizes
the total probability assigned to the normalized target's spelling variants
among the top 1,024 candidates. Training skips lists where the target is
absent. Evaluation includes them. No options or prompt features go into
the network.

The local scores use five-fold cross-validation grouped by lowercased,
trimmed intermediate. Gold labels assign folds for evaluation only.
The ranker that scores a question has never trained on that target.
The underlying J++ fit did include 80 of the 500 scored questions.
`concept_holdout` in each benchmark card compares exact passes against
`patch-zero` on association, poetry and user modeling excluding those
overlaps. It requires the saved patch-zero readouts. These are
within-family estimates and do not establish transfer to new task types.

Files 0 through 4 in `output/<name>/` are evaluation fits. Fit 5 trains
on the full semantic subset and scores practice. The export command
packages fit 5, task-v1 and the needed vocabulary features as
`output/<name>/<name>.safetensors` and compares single-visit CPU scores
against batched inference. It does not publish the bundle. The helper
`concept_scores` in `concept_export.py` takes masked J++ top-k values
and indices on the same device as the bundle. Sort by descending score
with stable ties before the existing token filter. Echo, contrast and
chorus also need the `support` helper. The bundle is an addition to the
existing J++ and patch weights and has not been tested on NDIF.
