# Shared language probe

Run from the repository root. Preparation downloads [Amazon MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive)
(FitzGerald et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The dataset contains short assistant requests translated across languages.
We collapse regional variants to their language code, normalize whitespace,
filter very short and long requests, and deterministically sample 64 train and
16 test examples per language from the official partitions. Half of each
split uses the challenge chat wrapper. The remainder uses plain text.

```sh
.venv/bin/python -m experiments.language.probe prepare
.venv/bin/python -u -m experiments.language.probe collect
.venv/bin/python -u -m experiments.language.probe train
```

Only collection needs NDIF credentials. Repeat it to resume completed batches
of 64. Use one collector at a time. Preparation selects a folder under
`data/` based on the sampled inputs. To change the sample size, pass
`--train-per-language` and `--test-per-language` to prepare, then collect again.

One CPU linear classifier sees all five visits from each training example.
We normalize each final-position state, subtract its visit's training mean,
and normalize again. The classifier weights and bias are shared.
`probe.safetensors` stores the means, weight, bias and ordered language codes
in the metadata. Use `predict(h, visit, weights).softmax(-1)` with weights
loaded on the activation device for a language distribution.

Training writes `metrics.json`. To repeat evaluation alone run
`.venv/bin/python -m experiments.language.probe eval`. Accuracy is reported
per visit for held-out MASSIVE requests, plain and chat subsets, and the local
spelling prompts if the benchmark cache is available. All languages compete
on the spelling set. The benchmark never supplies training examples.
These are language accuracies. A spelling score gain requires a separate
reranking experiment. Mixed-language prompts and unseen languages can
still produce confident errors.
