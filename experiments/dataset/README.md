# Local lens evaluation
For a complete cached lens run, use `benchmark my-idea-v1` (see the [benchmark guide](../benchmark/README.md)).

The [WorkspaceBench import](WSB.md) and four local source files feed this
selection. Keep the ignored files `source/misspell.jsonl`,
`source/multihop_multilingual.jsonl`, `source/paired_geography.jsonl`, `source/hard.txt` and
`source/wsb/` on the evaluation machine. From the repository root, run

```sh
.venv/bin/python -m experiments.dataset.build_eval
```

This replaces the two generated files under `generated/evaluation/`. Use
`public/questions.jsonl` for the runner. Keep `private/questions.jsonl`
for scoring. The builder uses the cached Inkling tokenizer. It makes no
inference calls. Score a runner output offline with

```sh
.venv/bin/python -m experiments.dataset.score_eval /path/to/readouts.jsonl
```

The local scorer applies competition question and pair rules, then weights
family scores using `WEIGHTS` in `score_eval.py`. Each family reports its
weight as a fraction. The overall score is the weighted sum rounded to four
decimals. The raw pass count does not capture partial credit or weighting.
Each inferred leaderboard dataset contributes 20%. These are hypotheses
from two submissions. C splits its weight equally across three families.
E is temporarily fixed at 2%, contributing 0.4 percentage points. The
100 paired geography questions remain cached but are skipped during evaluation.
Other families remain visible for diagnosis. Training quotas are unchanged.

| Proxy | Family | Questions | Weight |
|---|---|---:|---:|
| A | Misspell | 130 | 20% |
| B | Arithmetic intermediates | 40 | 20% |
| C | User modeling, poetry, association | 57, 60, 80 | 20% total |
| D | Chain intermediates | 40 | 20% |
| E | Fixed at 2% | 0 evaluated | 20% |
| Diagnostic | Wrong intermediate, knowledge cutoff, multilingual, multihop_multilingual, model multihop, multilingual_st, multihop_st | 12 each | 0% |
| Diagnostic | Basic readout | 9 | 0% |

The ignored file `source/hard.txt` adds 30 authored English prompts each
for user modeling, poetry, association and spelling. For each five-choice
menu the following five clues correspond to the targets in menu order.
Spelling lines contain a corrected word and prompt separated by a pipe.
The new targets reflect intended answers and have no independent behavioral
verification. Wrong intermediates retain only measured WSB cases. The
singleton multilingual_multihop is excluded. Sampled banks prioritize
distinct targets, and geography retains ten pairs per language.

The 470 multiple-choice rows have 94 targets per slot. Each geography
pair uses one language, one menu and two cities in different countries.
The hidden bridge is the country. The answer is the capital. The prompts
use French, Spanish, Italian, German and Portuguese. These authored rows
have structural checks only. Inkling performance is unmeasured.

The spelling prompts end with a typo. Score a layer if any individual
token matches the entire corrected word after lowercasing and trimming
whitespace. The offline scorer implements this check because the stock
string judge expects options. No semantic judge is used. WSB multilingual
concepts, bridges and local multihop have separate family scores.

Two independent splits are in `groups`. Select one before tuning.
`target_split` (480/120) keeps each lowercased intermediate together and keeps all
geography pairs in development. `family_split` (420/180) reserves paired geography and
association to test new prompt formats. Both keep pairs intact. The scorer
reports each split within each family. Neither split guarantees separation
of synonyms or translations.

## Activation storage

Store the input `h` for the final token at all 48 visits in one contiguous
BF16 tensor of shape [600, 48, 2304]. Save the row IDs and visit order.
This uses 132,710,400 bytes before metadata. Inkling appends the input
of each boundary layer to the block list after the layer runs. Reconstruct
the list for a visit from earlier saved inputs in order.

| Visits | Indices into saved h for block states |
|---|---|
| 0 | Empty |
| 1–6, 18, 30 | 0 |
| 7–12 | 0, 6 |
| 13–17 | 0, 6, 12 |
| 19–24 | 0, 18 |
| 25–29 | 0, 18, 24 |
| 31–36 | 0, 30 |
| 37–42 | 0, 30, 36 |
| 43–47 | 0, 30, 36, 42 |

The loop resets at visits 18 and 30. Storing separate copies of the 112
block vectors per input adds 516,096,000 bytes. Padding all visits to
four block vectors increases the total to 1,105,920,000 bytes. These
figures exclude logits, model weights, intermediate module outputs and
other token positions. Check reconstruction against a small live trace
before collecting the full set.

# Arithmetic datasets

Run this command from the repository root.

```sh
.venv/bin/python -m experiments.dataset.generate
```

The generator uses the Inkling tokenizer. Set `HF_HUB_OFFLINE=1` to use a cached copy.
It does not run the model or submit an entry.

By default, the generator writes 100 questions per family with seed 42 and 10 options.
Use `--family arithmetic` for expressions or `--family chain` for written instructions.
Use `--options 5` to match the practice set.

```sh
.venv/bin/python -m experiments.dataset.generate --family chain --count 250 --seed 7 --options 5 --output experiments/dataset/generated/trial7
```

Each run replaces the selected files under the output directory.
Keep generated files in the ignored `generated/` directory.

- Set the runner's `DATASET_PATH` to the absolute path of `generated/<family>/public/`.
- Use `generated/<family>/private/questions.jsonl` for scoring. The target is the first result.
  The answer is the final result. Each option must fit in one Inkling token.

The generator cycles through shuffled operation pairs. It skips pairs when it cannot
find an unused prompt in 2,000 attempts. Different seeds can produce overlapping
questions. Split one generated set for development and validation.

## Paired calendar challenge

This standalone candidate for Dataset E tests whether the lens follows a
one-day shift. The subject and scoring format of E remain unknown. The task
uses 50 pairs with shuffled weekday-to-letter mappings. Within each pair only
the offset changes. The requested answer is a letter and the lens target is
the weekday. All seven weekdays appear, so copying the same prominent day
cannot pass both questions. The five judge options are shared within a pair.
Each target slot occurs 20 times. A pair passes only when both votes win.

Run from the repository root with the cached tokenizer and NDIF credentials.
The output is independent of the 600-question cache and dashboard.

```sh
.venv/bin/python -m experiments.dataset.paired_calendar
bank="$PWD/experiments/dataset/generated/paired_calendar"
mkdir -p "$bank/current"
(
  cd submission
  DATASET_NAME=paired_calendar DATASET_PATH="$bank/public" OUTPUT_DIR="$bank/current" \
    MODEL_ID=thinkingmachines/Inkling-2-Mini NDIF_HOST=https://api.ndif.us \
    ../.venv/bin/python ../runner/lens.py submission.yaml
)
.venv/bin/python -m experiments.dataset.paired_calendar --score "$bank/current/readouts.jsonl"
```

The exact-match scorer reports the fraction of pairs passed, including
breakdowns by direction. Labels follow calendar arithmetic. Model answers
have not been checked, so a miss can also reflect a model error.
