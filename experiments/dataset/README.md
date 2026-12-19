# Inkling training data

The [private Hugging Face dataset](https://huggingface.co/datasets/jadonm/inkling-lens-training) contains Parquet splits, PNG archives, source notices and the token mask. The dataset card shows how to load the splits and extract the images. Run `.venv/bin/python -m experiments.dataset.export` to rebuild the local upload directory without publishing anything.

```python
from experiments.dataset import load, training_inputs

train = load()
validation = load("validation")
singles, pairs = training_inputs(train)
```

By default, `load()` selects **3,000 rows per category** without replacement (12,000 total). It retains all 24 role pairs and caps each intermediate at 40 occurrences across categories, ignoring case and surrounding whitespace. This balances the four categories, not every family or distractor. Use `load(seed=43)` to draw a different sample or `load("full")` to access the full training pool. Validation stays fixed.

| Subset | Full training pool | Validation |
|---|---:|---:|
| Semantic, including one-hop recall | 69,095 | 2,011 |
| Multihop | 8,034 | 145 |
| Arithmetic | 8,154 | 468 |
| Image | 46,785 | 5,446 |
| **Total** | **132,068** | **8,070** |

The expanded datasets live in `.leaderboard/training/expanded/`. The original dataset and PNGs stay in `.leaderboard/training/hf/`. Use `load("original")` for the old dataset. Loading any split sets `DATASET_PATH` for the runner.

## Sources

- [BRAVO](https://huggingface.co/datasets/garipovroma/inkling2-mini-public-bridges-bravo) provides RELATIONS, CounterFact and MQuAKE questions.
- [DELTA](https://huggingface.co/datasets/garipovroma/inkling2-mini-dfamilies-echo) provides analogies, spelling, definitions, sequences and held words from the `checked/` files. Some training rows were never checked by the model.
- [GOLF](https://huggingface.co/datasets/garipovroma/inkling2-mini-golf) provides poetry, emotions, preferences, held words and typos.
- [Restart families](https://huggingface.co/datasets/garipovroma/inkling2-mini-restart-families) provide arithmetic, calendar, factual chains, multilingual questions and WorkspaceBench items.

These are local research data with mixed licenses, including noncommercial and share-alike sources. Keep the source notices and check the terms before redistribution.

## Construction

Published validation prompts take priority over training duplicates. We compare prompts ignoring case, whitespace and chat wrapping. The source splits differ, so entities and templates can overlap across collections. Original role pairs stay together. All text questions come from existing datasets.

### Image questions

The split contains 6,864 training photos and 803 validation photos, with 214 object labels.

| Task | Train | Validation |
|---|---:|---:|
| Object | 26,263 | 3,047 |
| Color | 11,832 | 1,392 |
| Brightness | 7,746 | 888 |
| Material | 944 | 119 |

`patches.py` uses [ADE20K](https://huggingface.co/datasets/1aurent/ADE20K) training shards 0, 4 and 8. Each photo is resized to a grid of 40 × 40 pixel patches, with ten patches on the longer side. A patch qualifies when the segmentation category at its center covers at least 85% of its pixels. The builder keeps one patch per distinct label per photo, preferring higher coverage.

- Objects use single-token category names or synonyms seen in at least three training photos.
- Materials require a consistent annotation across instances of the category in that photo.
- Color and brightness use pixel thresholds. These labels are approximate.

The original photos keep their previous split. For other photos, a hash of the image ID assigns roughly 10% to validation. Each question uses a task prompt shared across the photo's patches. The read position identifies the particular patch. Keep the image path and read position when deduplicating. The PNGs live in `.leaderboard/training/hf/patches/`.

For imported text, the read position is the last token of the supplied `model_input`. The trainer uses `correct` and `distractors`. The extra `correct_ids` field lists whole-token spelling variants for future use. Published validation options are preserved when representable. For rows without options, we prefer the distinct final answer when appropriate, then sample other labels of the same kind and family. Source, family and ID identify each imported row.

`training_inputs` includes each selected row once. The current trainer materializes all image tensors before training. Use smaller batches of questions to limit host memory. `score(data, passed)` weights each subset by 0.2 and requires both members of a role pair to pass.

## Rebuild the expansion

With the original dataset, cached Inkling processor, ADE20K shards and token mask in place, run from the repository root. The download is only needed if the text source files are missing. Run the patch builder last because it replaces the small image subsets created by `expand`.

```bash
.venv/bin/python -m experiments.dataset.download
.venv/bin/python -m experiments.dataset.expand
.venv/bin/python -m experiments.dataset.patches
```

## Original dataset only

Run `.venv/bin/python -m experiments.dataset.build`. This uses the prepared local WorkspaceBench files under `.leaderboard/training/source/wsb/`, the 60 authored multilingual questions under `source/`, and the cached Inkling processor and ADE20K training shards. Keep the prepared files when moving the project. They are ignored by Git.

- [WorkspaceBench Inkling banks](https://github.com/camila-blank/workspace-bench/tree/e2cde7f50434de19b7ea3ab4ebcaa39b81b48ab5/adapted/inkling-2-mini) supply the text tasks. Role prompts ask for the actor's role. See the local source directory's LICENSE and NOTICE.md for upstream terms, including the two additional Transluce user examples in user_extra.jsonl. Check those terms before redistribution.
- [ADE20K](https://huggingface.co/datasets/1aurent/ADE20K) supplies photographs, masks and material annotations. The builder resizes to a 40-pixel grid, requires at least 85% label coverage per patch and derives color and brightness from pixels. Labels are automatic.
- Arithmetic mixes 40 direct questions and 160 chains of two to four operations. The trace starts with the initial value, and `trace[target_step]` gives the target. Chains always target a nonfinal result.

The original dataset has no validation split.
