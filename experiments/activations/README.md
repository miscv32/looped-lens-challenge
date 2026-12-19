# Inkling evaluation activations

Run from the repository root with the existing environment and NDIF credentials.

```sh
.venv/bin/python -u experiments/activations/collect.py --batch-size 64
```

Use the same command to resume. Run one collector at a time. Each session
runs one trace per question. The first three questions test the block inputs.
The next request measures up to 16 questions. Subsequent requests use the
specified batch size (1 to 100). A failed or interrupted session can repeat.
Each complete batch is saved by atomic rename under ignored `data/current/`.

The collector checks the public JSONL hash, ordered IDs, model configuration,
cached Hugging Face revision, visits and package versions before reuse.
Move the whole data directory aside to start an incompatible collection.
The revision identifies the local model files. NDIF controls deployed weights.

After validation, `data/current/h.safetensors` holds one contiguous BF16 tensor
named `h`, in public question order. `metadata.json` includes the file hash.
The collector removes batch files after checking the final file.
Keep the manifest and request log for resume and accounting.

Load a row locally without NDIF.

```sh
.venv/bin/python - <<'PY'
from experiments.activations.loader import Activations

data = Activations()
qid = data.metadata["ids"][0]
h, block_states = data.get(qid, 43)
print(h.shape, block_states.shape)
PY
```

Visits are zero-based. Each boundary appends its input for subsequent
visits. Visits 18 and 30 restore the pre-loop block at visit 0. The loader
selects earlier rows of the same question to reconstruct the blocks.

## Current collection

The 600-row cache reuses 480 rows with identical IDs, inputs, read positions
and read tokens from the verified earlier cache. The other 120 rows come
from two NDIF sessions of 60 new prompts each. A fresh collection without
a cache runs the pilot and collects the entire set.
