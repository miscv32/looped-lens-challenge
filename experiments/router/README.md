# Three-way task probe

## Use task-v1

The self-contained [task-v1 weights](task-v1.safetensors) work without the
original dataset, activation cache or training runs.

```python
from experiments.router import CLASSES, classify, load_classifier

weights = load_classifier("task-v1", device=block_states.device)
route = classify(block_states, layer, weights)
name = CLASSES[route.item()]  # single example
```

Load once per device. For batched inputs the result is a tensor of class IDs
(0 visual, 1 numeric, 2 semantic). For cached all-visit activations use
`classify(h[:, [0, 30, 36, 42]], 43, weights)`. The same decision applies
at visits 43–47. The visit-42 probe trained on 8 examples per class detects
visual inputs. Otherwise the visit-36 probe trained on 16 per class chooses
numeric or semantic. Selection scores were 97.2% balanced accuracy on cached
text and 99.0% on the three-class holdout.

For a submission, place the self-contained `classify` function from
[`__init__.py`](__init__.py) in the lens module with `import torch`.
Fetch the weights via `lenses.fetch` from a published Hub artifact and cache
them in float32 per device. The local loader is for experiments only.
To reproduce the artifact from the original fits, run
`.venv/bin/python -m experiments.router.export`.

## Train and evaluate probes

From the repository root, run

```sh
./train task-probe
```

Training prepares the data if needed, collects all 48 visits on NDIF with the
existing activation collector, then fits on CPU. Only collection needs NDIF
credentials. Repeat the command to resume. Two batches of 64 text prompts and
four batches of 16 images are saved under `data/<manifest hash>/`. The command prints classification accuracy and saves metrics locally.
Repeating a completed run refreshes the metrics offline using saved weights.
Open `./train --dashboard` to see saved batch progress or balanced accuracy by
visit and training size. The dashboard rebuilds when training finishes.
There is no leaderboard submission or lens pass rate for this experiment.

Each class has 32 training and 32 held-out examples, split evenly between
plain and chat formats. Labels describe intended tasks. No model completions
or intermediate answers are used for fitting.

* Visual uses [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10)
  photos resized to 160 × 160. We partition the public test shard by category,
  reserving ships and trucks for evaluation with different prompts. Half the
  reads are on patch tokens and half on the last text or chat token.
* Numeric uses generated expressions, word problems and operation sequences
  with separate evaluation templates.
* Semantic uses [SQuAD](https://huggingface.co/datasets/rajpurkar/squad)
  train and validation questions with alphabetic answers, without the passages.
  A quarter contain digits. Text-only reads use the last token.

The probe learns one linear map per visit from normalized, centered h using
ridge regression with penalty 0.1 and an unpenalized intercept. The weights
in `probe.safetensors` use 32 examples per class. Smaller nested fits are
saved as `probe-4.safetensors`, `probe-8.safetensors` and `probe-16.safetensors`.
Use `predict(h, visit, weights).argmax(-1)` with weights on the same device.
Scores are uncalibrated. Class order is visual, numeric, semantic.

The console shows mean class recall at visits 43–47. In `metrics.json`,
arrays are indexed by visit 0–47. Confusion matrices have true classes in
rows and predictions in columns. Compare learning curves on both datasets
at the same visits. The optional cached benchmark uses arithmetic and chain
intermediates as numeric and selected language and knowledge families as
semantic. Visual predictions there count as errors. It has no visual examples,
so balanced accuracy averages only the two represented classes.

A high visual score can reflect image presence alone. This experiment cannot
distinguish visual arithmetic from other image tasks or establish that routing
improves intermediate recovery. With 32 held-out examples per class, one error
moves class recall by 3.125 percentage points.

## Block states

After fitting, run `.venv/bin/python -m experiments.router.blocks` offline.
It enumerates the stored states available at each of the 48 visits, deduplicates
identical source sets, and averages raw ridge scores for each nonempty subset.
It ranks by cached balanced accuracy and writes all results to `blocks.json`
beside the weights. Each source is the visit at which the state was originally
read as h. The visits field lists where the subset is available through
block_states alone. Scores used for selection are exploratory.

For each ordered pair the sweep also tries a two-stage decision. The visual
probe gets first choice if its top class is visual. Otherwise the text probe
chooses between numeric and semantic. Each probe can use any fitted size.
These records identify source visits with `visual` and `text`.
