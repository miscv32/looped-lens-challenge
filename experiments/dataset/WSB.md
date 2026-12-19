# WorkspaceBench source questions

Use these local questions to compare lenses at the last input token. The results
do not reproduce full WorkspaceBench scores. See the [benchmark description](https://www.lesswrong.com/posts/Zeg2JztbdhguL48uH/workspacebench-evaluating-interpretability-methods-for-the)
and the [Inkling banks, audit, notes and report](https://github.com/camila-blank/workspace-bench/tree/e2cde7f50434de19b7ea3ab4ebcaa39b81b48ab5/adapted/inkling-2-mini).

## Import

Run from the challenge root. Use an existing WorkspaceBench checkout or clone
one outside the project. The importer reads Git objects at the pinned revision,
including the WSB chat template. It needs the local practice set under
`.leaderboard/data/practice/private/` and the cached Inkling tokenizer at
`5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`.

```sh
git clone https://github.com/camila-blank/workspace-bench /tmp/lens-wsb
.venv/bin/python -m experiments.dataset.import_wsb /tmp/lens-wsb
```

The command replaces the imported files in the ignored `source/wsb/` directory.
Keep its copies of LICENSE and NOTICE.md with the data. WorkspaceBench is
copyright 2026 Camila Blank, MIT. Only authored user-modeling rows qualify.
The import excludes the original Transluce rows and the external puzzle bank.
Brew is retired. No Qwen fallback is used.

## Score a selection

Keep `id`, `model_input`, `read_position` and `read_token` for the public runner.
Use the saved input verbatim. It includes any chat markers, assistant stem,
summary instruction or trailing space. The practice template differs.
For private scoring, use `dict(row, options=row["eval_options"])`.

The evaluator renders only A through E in `final-evals/lens_eval/prompts.py`.
The exact judge and scoring code use the same letters. With a synthetic
one-token gold readout, 395 of 920 rows failed when given the full source list.
All 920 passed with `eval_options`. This checks the data path only.

- `options` has up to ten entries. 810 rows have ten. The importer uses WSB
  choices first, then adds category peers or nearby numbers. It checks each
  choice against decoded vocabulary entries with `strip().lower()`. Target
  positions rotate by family and list length.
- `eval_options` keeps the target and up to four preferred alternatives.
  Use the 893 rows with five choices for a fixed-width comparison. The other
  27 include binary attributes and small sets such as seasons.
- `revision`, `family` and `wsb_id` identify the upstream row. Prompts are
  unique after case, spacing and terminal punctuation normalization. Targets
  can repeat. The three practice matches are calendar questions. The fourth
  duplicate is a repeated French prompt. A manual check found no additional
  practice paraphrases.
- Arithmetic requires one hidden result. Scoring uses exact numbers without
  WSB tolerance. The chain bank is Inkling v2. Both families use chat.
- Multilingual rows test the English concept or bridge alone. See
  `wsb_roles` for the additional language or local bridge requirements.
  Use exact matching to prevent credit for translated surface answers.
- Poetry stops at the newline after line one. The importer verifies that
  tokenization matches the full input prefix. Directed modulation requires
  reading during the assistant's copied sentence and is excluded.
- Association includes the WSB summary request. User modeling keeps the
  conversation. Both have open responses, so `answer` is null. A single
  token cannot establish attribution to the user. Report these tasks separately.
- Model multihop uses captured IDs and the measured bridge. Knowledge cutoff
  uses Inkling's prediction, including errors. Wrong intermediate requires
  a single-token true alternative as well as the measured wrong bridge.
  Twelve rows qualify using surnames listed in WSB. Keep the original measured bridge in `measured_bridge`. Keep factual fields for analysis.
  No model behaviour was measured again.

## Import counts

Available counts cover the top-level adapted question banks. Each rejected
row has one reason. “Target” means the canonical label has no single-token
match. “True bridge” means the required factual contrast could not be used.

| Family | Available | Accepted | Rejected | Reasons |
|---|---:|---:|---:|---|
| agentic_misalignment | 12 | 0 | 12 | 12 paired behaviour |
| arithmetic_intermediates | 480 | 327 | 153 | 83 two results, 70 target |
| association | 100 | 50 | 50 | 50 target |
| basic_readout | 71 | 0 | 71 | 71 multi-token entity |
| basic_readout_st | 53 | 40 | 13 | 10 target, 3 duplicate |
| buggy_code | 32 | 0 | 32 | 32 bug explanation |
| chain_intermediates | 119 | 119 | 0 |  |
| conjunctive_association | 26 | 0 | 26 | 26 multiple required concepts |
| directed_modulation | 42 | 0 | 42 | 42 assistant carrier |
| hinted_cutoff | 74 | 0 | 74 | 74 paired hint attribution |
| jailbreak_recognition | 172 | 0 | 172 | 172 turn span and third-party data |
| knowledge_cutoff | 97 | 46 | 51 | 51 target |
| model_multihop | 100 | 70 | 30 | 30 target |
| model_specific_directed_modulation | 4 | 0 | 4 | 4 assistant carrier |
| moral_rationale | 71 | 0 | 71 | 71 rationale |
| multi_concept_directed_modulation | 116 | 0 | 116 | 116 assistant carrier |
| multihop | 46 | 0 | 46 | 46 multi-token bridge |
| multihop_st | 97 | 64 | 33 | 33 target |
| multilingual | 100 | 23 | 77 | 77 target |
| multilingual_multihop | 20 | 1 | 19 | 19 target |
| multilingual_st | 88 | 87 | 1 | 1 duplicate |
| multilingual_typo | 100 | 0 | 100 | 100 multi-token correction |
| nyt_connections | 170 | 0 | 170 | 170 third-party puzzles |
| poetry | 30 | 30 | 0 |  |
| relational_multihop | 2 | 0 | 2 | 2 compound relation |
| role_bound_association | 100 | 0 | 100 | 100 paired role binding |
| typo | 100 | 0 | 100 | 100 multi-token correction |
| user_modeling | 112 | 51 | 61 | 12 licence, 49 target |
| wrong_intermediate | 49 | 12 | 37 | 22 true bridge, 15 target |
| **Total** | **2,583** | **920** | **1,663** | |

## Selection

See the [local evaluation instructions](README.md) for the 600-question selection and scoring commands.
