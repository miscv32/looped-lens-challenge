"""Cache the running states used by train.py, one safetensors shard per NDIF request."""
import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from random import Random
from zipfile import ZipFile

import nnsight
import pyarrow.parquet as parquet
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from runner.lens import batches, load_entry, model_inputs, visit_address

MODEL = "thinkingmachines/Inkling-2-Mini"
ROOT = Path(__file__).resolve().parent
TRAINING = ROOT / ".leaderboard/training"


def extract(model, inputs, addresses, remote=True):
    with model.session(remote=remote):
        rows = []
        for tensors, position in inputs:
            with model.trace(tensors) as tracer:
                states = []
                for layer, run in addresses:
                    for _ in tracer.iter[run]:
                        h = model.model.language_model.layers[layer].inputs[0][0]
                        states.append(h[0, position].detach().to("cpu", copy=True))
            rows.append(torch.stack(states))
        result = nnsight.save(torch.stack(rows))
    return result


def pilot_rows(table, split):
    """Keep all paired rows and sample the remaining slots within each category."""
    size = 600 if split == "train" else 100
    rng = Random(42)
    singles = defaultdict(list)
    pairs = defaultdict(list)
    for i, (category, pair) in enumerate(zip(table["category"].to_pylist(),
                                             table["pair_id"].to_pylist())):
        (pairs if pair else singles)[category].append(i)
    indices = []
    for category in sorted(set(singles) | set(pairs)):
        indices.extend(pairs[category])
        indices.extend(rng.sample(singles[category], size - len(pairs[category])))
    return table.take(sorted(indices))


def dataset(split, repo, limit, pilot=False):
    root = TRAINING / "hub"
    images = TRAINING / "hf"
    if repo:
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(repo, repo_type="dataset",
                                      allow_patterns=[f"data/{split}.parquet", "images/*.zip"]))
        images = TRAINING / "images" / root.name

    table = parquet.read_table(root / "data" / f"{split}.parquet")
    if pilot:
        table = pilot_rows(table, split)
    if limit is not None:
        table = table.slice(0, limit)
    if repo:
        needed = {name for paths in table["images"].to_pylist() for name in paths}
        for archive in sorted((root / "images").glob("*.zip")):
            with ZipFile(archive) as z:
                for name in needed.intersection(z.namelist()):
                    if not (images / name).exists():
                        z.extract(name, images)
    os.environ["DATASET_PATH"] = str(images)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "validation", "full"], default="train")
    parser.add_argument("--repo", help="HF dataset ID, defaults to the local export")
    parser.add_argument("--output", type=Path, default=TRAINING / "activations")
    parser.add_argument("--limit", type=int, help="Extract only the first N rows for testing")
    parser.add_argument("--pilot", action="store_true", help="Balanced 2,400 train or 400 validation rows")
    args = parser.parse_args()
    if args.pilot and (args.limit is not None or args.split == "full"):
        parser.error("--pilot requires train or validation without --limit")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    _, visits = load_entry(ROOT / "submission/submission.yaml")
    table = dataset(args.split, args.repo, args.limit, args.pilot)
    folder = args.output / args.split
    if args.pilot:
        folder = args.output / "pilot" / args.split
    if args.limit:
        folder = args.output / f"preview-{args.limit}" / args.split
    folder.mkdir(parents=True, exist_ok=True)
    model = nnsight.TransformersModel(MODEL, task="image-text-to-text")
    config = model.config.text_config
    addresses = [visit_address(config, v) for v in visits]
    offset = 0
    for batch in batches(row for chunk in table.to_batches(512) for row in chunk.to_pylist()):
        end = offset + len(batch)
        path = folder / f"{offset:06d}.safetensors"
        labels = [{k: q[k] for k in ("id", "category", "pair_id", "correct", "correct_ids",
                                     "distractors", "read_position")} for q in batch]
        metadata = {
            "model": MODEL, "visits": json.dumps(visits), "rows": json.dumps(labels),
            "sha256": hashlib.sha256(json.dumps(batch, sort_keys=True).encode()).hexdigest(),
        }
        shape = (len(batch), len(visits), config.hidden_size)
        if path.exists():
            with safe_open(path, framework="pt") as f:
                if f.metadata() != metadata or tuple(f.get_slice("h").get_shape()) != shape:
                    raise ValueError(f"Incompatible cache at {path}. Choose a new --output.")
        else:
            built = {}
            inputs = []
            for q in batch:
                key = (q["model_input"], *q["images"])
                if key not in built:
                    built[key] = model_inputs(model, q)
                inputs.append((built[key], q["read_position"]))
            h = extract(model, inputs, addresses)
            if h.shape != shape or h.dtype != torch.bfloat16 or not torch.isfinite(h).all():
                raise ValueError(f"Invalid activations for {path}: {h.shape}, {h.dtype}")
            tmp = path.with_suffix(".tmp")
            save_file({"h": h}, tmp, metadata=metadata)
            tmp.replace(path)
        offset = end
        print(f"{args.split} {end}/{len(table)}  {path}", flush=True)


if __name__ == "__main__":
    main()
