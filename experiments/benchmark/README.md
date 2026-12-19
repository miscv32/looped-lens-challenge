# Benchmark a lens

Use `./benchmark sft-quick`, `./benchmark sft`, `./benchmark sft-medium` or `./benchmark sft-large` for the [shared supervised lens](../tuned/README.md#shared-supervised-lens). These replay locally and report held-out text and image scores separately.

Use the same name for training and evaluation. For a [J-lens](../tuned/README.md#j-lens), use `jlens-v1` in both commands.

```sh
train pile-v1
benchmark pile-v1
```

From the repository root, use `./train` and `./benchmark` if the launchers
are outside your PATH. A completed training run supplies the layer indices
and weights. The benchmark applies each affine map locally to the cached
states, then runs Inkling's final norm, vocabulary projection and soft cap
on NDIF. The weights stay local. The command never reads the active submission.

Unknown names fail before any NDIF request. Repeat a completed benchmark
to show its saved score. If practice is missing, only practice runs again.
The command saves the main score before starting practice.

Practice uses the same lens and local exact matching on the 10 questions in
`.leaderboard/data/practice` (populated by `.venv/bin/python submit.py --local`).
The first run caches their states separately on disk using NDIF. Each named
run writes `practice.jsonl` and `practice.log` beside the main readouts.
The CLI and dashboard report practice separately from the weighted score.
Archived runs need their original weights or lens snapshot to add practice.


New runs need NDIF credentials, the [dataset](../dataset/README.md) and its
[activation cache](../activations/README.md). The benchmark scores 500 of the 600 cached
questions by local exact match. It skips paired geography before decoding
and assigns Dataset E a fixed 2% at 20% weight. The leaderboard uses a semantic judge.
`experiments/benchmark/output/<id>/` contains readouts, an NDIF log and
`score.json`. The score records the training settings and weights digest.

## Residual attention presets

These two IDs select standalone lenses instead of the current submission.

```sh
benchmark logit-lens-uniform-attn
benchmark logit-lens-mean-residual-attn
```

Both use the ten visits from the saved `logit-lens` baseline. Uniform attention
averages the RMS-normalised block states, including the current state. Mean
residual attention averages one read per distinct sublayer query. Q, K and V
each count once. Repeated visits and the final readout add no extra queries.


## Readout coverage

Run `./benchmark franken-coverage` to compare eight variants against
`franken-language-nonen-1`. The sweep reuses the language projection cache.
Missing projections require NDIF access. No fitting is involved.

Run `./benchmark franken-coverage-clean-nolang` to apply the same cleaning
and refilling as `clean` with the original J++ word rankings. This skips
the language probe and preserves Franken's numeric predictions.

The `special` and `fill` runs isolate special-token removal and refilling.
`clean` combines them, using 64 candidates and widening to 1,024 if needed.
All remaining variants start from `clean` and retain the original numeric
predictions. The following suffixes describe each change.

- `diverse` penalizes words more than one logit below the top candidate
  by 0.5 per earlier visit containing them, capped at one logit.
- `numeric-43`, `numeric-45` and `numeric-both` prioritize up to three
  additional decimal tokens within five logits of the leading candidate.
- `diverse-numeric` combines diversity and both numeric visits.

Each variant writes its own score and readouts under `output/franken-coverage-*`.
The dashboard includes practice separately. Diversity uses the earlier
readouts for the same question and is a benchmark-only experiment.
This sweep leaves the submission and previous baseline results unchanged.

## Dashboard

Run `benchmark --dashboard` to open [the dashboard](output/index.html).
On WSL this uses the default Windows browser. Refresh after a benchmark
finishes. Rebuild it manually with `.venv/bin/python -m experiments.benchmark.dashboard`.
Each table compares named runs with the same dataset and judge. The numbers
below each name are layer visits. Blue scores mark the highest value in each
row. Hover over a score for counts or click a name for the full JSON.

### Late logit lens with deduplication

Run `./benchmark logit-lens-late-dedup` without training. Like
`logit-lens-late`, it reads visits 43–47. It projects the cached states
again because the saved baseline contains only ten candidates per visit.
From the top 30 at each visit it keeps the first ten distinct nonempty
tokens, ignoring surrounding whitespace and case for comparison and
preserving the highest-ranked spelling.

## Token bias

```sh
./benchmark jlens-v3-token-bias
./benchmark jpp-benchmark-dev-token-bias
```

Both reuse the base weights and deduplication. J-lens v3 uses the v2 checkpoint
when v3 has no separate checkpoint. J++ keeps its alphanumeric filter and
its 80-question training overlap. No training or external classifier is needed.

After softcapping and before top-30 selection, add 5 to decimal tokens and
English weekday and month names. Subtract 5 from the generic terms in
[token_bias.py](token_bias.py). Matching ignores case and surrounding whitespace.
The same adjustment applies to every question, including ambiguous words like
“May”. Compare each score against its own base, including losses outside arithmetic.

## Specificity and conditional number boosts

```sh
./benchmark jpp-benchmark-dev-idf
./benchmark jpp-benchmark-dev-numbers
./benchmark jpp-benchmark-dev-idf-numbers
```

All three use the saved J++ benchmark-dev weights, its alphanumeric filter,
deduplication and visits 43–47. The first command to run computes all three
sets of top-30 IDs per batch on NDIF. The others reuse those IDs in
`output/.adaptive/`. Practice runs separately with the same rules.
The underlying weights overlap 80 benchmark questions.

- IDF counts each normalized token once per document across the pinned Pile-10k
  corpus. Strip whitespace and lowercase decoded tokens. Add half of
  `min(6, ln((N + 1) / (df + 1)))`, rounding IDF to tenths before scaling.
  This is a rarity proxy. Unseen tokens get the maximum bonus, including
  uncommon fragments and non-English words.
- Numbers use the total softmax probability of decimal tokens after masking,
  before IDF, separately for each question and layer. Add
  `5 * sigmoid((mass - 0.02) / 0.005)` to every decimal token.
- The combined variant adds both adjustments before ranking. Neither adjustment
  uses prompts, options or evaluation labels. The numeric boost preserves the
  ordering among numbers when applied alone.

The shared cache keys include model revision, adjustment settings, vocabulary
codes and translated states. Run times include cache effects.

## Uncapped Pile-validation IDF

```sh
./benchmark jpp-benchmark-dev-pile-idf-05
./benchmark jpp-benchmark-dev-pile-idf-10
./benchmark jpp-benchmark-dev-pile-idf-25
./benchmark jpp-benchmark-dev-pile-idf-50
```

The suffix gives the IDF multiplier in hundredths. Compare with
`jpp-benchmark-dev-numbers` for zero IDF. All four use the same number boost,
J++ weights, mask and deduplication as that control. Each batch shares one
NDIF projection across the four strengths, including practice.

The first run counts documents locally across all nine shards of the pinned
`pietrolesci/pile-validation` dataset. Each row counts once per normalized
token spelling, ignoring case and surrounding whitespace. The raw counts
are cached in `output/.adaptive/df-*.safetensors`. To prepare them separately
with cached data, run from the repository root:

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m experiments.benchmark.pile_idf
```

The adjustment adds the multiplier times `ln((N + 1) / (df + 1))`, rounded
to tenths before scaling. Unseen tokens have the largest IDF, approximately
12.3. No manual cap is applied. The one-byte code per token holds IDF and
a decimal flag, with 255 reserved for masked tokens. Only the codes and
translated states are needed on NDIF. The corpus stays local.

## Patch-zero

Run `./benchmark patch-zero` after `./train patch-zero`. This replays the
saved `zero-442/patch-v1.safetensors` bundle using the submission's router,
patch decoder and Franken ranking functions. It reuses the Franken projection
cache and practice states. Missing projections or practice states require NDIF.
The patch collector must already have run. No Hub upload is needed.

The standard 500-question benchmark and practice score use routed readouts.
The dashboard separately reports ADE20K test recall over in-vocabulary labels,
with the training-frequency baseline. Only images with cached visit 42 can be
checked against the full router. The weighted score keeps the usual Dataset E
placeholder. Repeating this command recomputes the metrics from the caches
and updates `output/patch-zero/score.json` and the dashboard.

## Franken-lens

Run `./benchmark franken-lens` with the saved `jpp-benchmark-dev` weights.
The benchmark uses plain J++ for words at visits 43–47. If the top ten
distinct logit lens tokens at visit 44 include a decimal number, that visit
alternates the logit lens and number-boosted J++ ranks. It keeps distinct
numbers first and fills remaining slots with words. Other reads omit numbers
unless that would leave an empty list. An empty list falls back to the first
plain J++ token. The decoder uses no IDF.

The 500-question score includes 80 questions used to fit J++. The score
file records that overlap. Practice runs separately.

## Language boost sweep

Run `./benchmark franken-language` after fitting the [shared language probe](../language/README.md)
and the Franken Lens base (`jpp-benchmark-dev`). The first run projects 500 benchmark
and 10 practice questions on NDIF. It caches the top 1,024 alphanumeric candidates,
their scores, and the original numeric reads under `output/.language/`. Later
sweeps reuse these batches. The vocabulary table uses the MASSIVE training
partition and pools tokens across case and outer whitespace.

Each visit uses its own raw state to predict the most likely language.
For alphabetic tokens add strength × probe confidence × token affinity.
Affinity is the positive log ratio of within-language frequency to the
mean frequency across languages, divided by log(51) and discounted by
count / (count + 1). Unknown words get zero boost. Numbers retain their
original slots. This is a shortlist approximation. Tokens below rank 1,024
cannot enter the result. The sweep writes separate cards for strengths
0, 0.5, 1, 2, 3, 4, 6 and 8. Card times cover local reranking and scoring only.
The development benchmark overlaps the base lens training data and is used
for strength selection. Scores are exploratory.
Use `./benchmark franken-language-nonen` to skip the boost whenever the probe predicts English.
