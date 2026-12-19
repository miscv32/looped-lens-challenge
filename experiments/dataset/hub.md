---
license: other
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.parquet
  - split: validation
    path: data/validation.parquet
  - split: full
    path: data/full.parquet
---

# Inkling 2 Mini lens training data

Private research collection. The balanced training split contains 12,000 rows, 3,000 per category with at most 40 per normalized target. It is a subset of the 132,068 rows in `full`. Do not concatenate those two splits. The 8,070 validation rows are separate. Templates and targets may overlap across sources.

```python
import os
from pathlib import Path
from zipfile import ZipFile
from datasets import load_dataset
from huggingface_hub import snapshot_download

repo = "jadonm/inkling-lens-training"
train = load_dataset(repo, split="train")
root = Path("inkling-images").resolve()
for archive in Path(snapshot_download(repo, repo_type="dataset", allow_patterns="images/*.zip")).glob("images/*.zip"):
    with ZipFile(archive) as z:
        z.extractall(root)
os.environ["DATASET_PATH"] = str(root)
```

The runner uses `model_input`, `images`, `read_position` and `read_token`. Images are PNGs stored once per photo across the archives. Each image row reads a single 40 × 40 patch. The training label is `intermediate`, represented by `correct` (one token ID) and `correct_ids` (whole-token spelling variants). Distractors are alternative token IDs. Keep both rows sharing a nonempty `pair_id` together. The included mask is for 200,058 output logits.

## Sources and terms

Mixed licenses apply, including noncommercial and share-alike sources. See the notices directory and original sources before reuse or redistribution. The collection includes local arithmetic and multilingual questions and these datasets.

- [ADE20K](https://huggingface.co/datasets/1aurent/ADE20K/tree/bbf21e2662a83fa741b7daac9cfd5a074b1b1056) resized photos with patch labels derived from masks, material annotations and pixels.
- [WorkspaceBench](https://github.com/camila-blank/workspace-bench/tree/e2cde7f50434de19b7ea3ab4ebcaa39b81b48ab5) Inkling banks and the additional user examples covered in the source notices.
