"""Compute Inkling document frequencies locally, keeping one count per spelling per row."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

CORPUS = "pietrolesci/pile-validation"
REVISION = "0ac66e6987bdfe5ccb77cbb5206ae58b21988960"


def init_worker(path, groups):
    from tokenizers import Tokenizer
    global tokenizer, group_ids
    tokenizer = Tokenizer.from_file(path)
    group_ids = groups


def count_group(task):
    from collections import Counter
    import pyarrow.parquet as pq
    path, index = task
    rows = pq.ParquetFile(path).read_row_group(index, columns=["text"])["text"]
    counts = Counter()
    total = 0
    for row in rows:
        ids = tokenizer.encode(row.as_py(), add_special_tokens=False).ids
        total += len(ids)
        counts.update({group_ids[i] for i in ids})
    return len(rows), total, counts


def frequencies(repo, revision, size, folder):
    import numpy as np
    from safetensors.numpy import load_file, save_file

    key = hashlib.sha256(json.dumps([repo, revision, size, CORPUS, REVISION]).encode()).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"df-{key}.safetensors"
    if path.exists():
        return load_file(path)

    import multiprocessing as mp
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokenizer_path = hf_hub_download(repo, "tokenizer.json", revision=revision)
    tok = Tokenizer.from_file(tokenizer_path)
    keys = [tok.decode([i], skip_special_tokens=False).strip().lower() for i in range(size)]
    groups = {}
    ids = [groups.setdefault(k, len(groups)) for k in keys]
    tasks = []
    for shard in range(9):
        name = f"data/train-{shard:05d}-of-00009.parquet"
        file = hf_hub_download(CORPUS, name, repo_type="dataset", revision=REVISION)
        tasks.extend((file, i) for i in range(pq.ParquetFile(file).num_row_groups))
    counts = np.zeros(len(groups), dtype=np.int64)
    docs = tokens = 0
    with mp.get_context("spawn").Pool(6, initializer=init_worker, initargs=(tokenizer_path, ids)) as pool:
        for i, (n, total, partial) in enumerate(pool.imap_unordered(count_group, tasks), 1):
            docs += n
            tokens += total
            counts[list(partial)] += list(partial.values())
            if i % 10 == 0 or i == len(tasks):
                print(f"Pile-validation {i}/{len(tasks)} groups, {docs:,} documents, {tokens:,} tokens", flush=True)
    result = dict(df=counts[ids], docs=np.array([docs]), tokens=np.array([tokens]),
                  numeric=np.array([k.isdecimal() for k in keys]),
                  keep=np.array([any(c.isalnum() for c in k) for k in keys]))
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        save_file(result, tmp.name)
        Path(tmp.name).replace(path)
    return result


if __name__ == "__main__":
    from experiments.activations.loader import DATA
    meta = json.loads((DATA / "metadata.json").read_text())
    frequencies(meta["model"], meta["revision"], 200058, Path(__file__).parent / "output/.adaptive")
