"""One supervised residual map for both image patches and text."""
import hashlib
import json
from itertools import batched

import torch
from safetensors.torch import load_file, save_file

from experiments.activations.loader import Activations
from experiments.dataset.sft import DATA, MODEL, build, build_medium, image_ids, load
from experiments.tuned.sft_remote import Lens, VISITS, fit, logits
from experiments.patch.probe import BATCH, BLOCKS, PATCHES, DATA as PATCH
from experiments.tuned.run import OUT

COLUMNS = BLOCKS + VISITS


def collect(rows, cache):
    """Use existing full traces first. Only download nine columns for new data."""
    from experiments.activations.collect import capture
    from experiments.patch.probe import inputs
    from runner.lens import model_inputs, visit_address
    from PIL import Image
    import nnsight

    model = None
    folder = DATA / "states"
    folder.mkdir(exist_ok=True)
    for batch in batched(rows, BATCH if "image" in rows[0] else 32):
        visual = "image" in batch[0]
        if visual:
            first = batch[0]["image"] // BATCH * BATCH
            original = PATCH / f"batch-{first}.safetensors"
            if original.exists():
                yield load_file(original)["h"][COLUMNS].permute(1, 2, 0, 3).flatten(0, 1)
                continue
            key = f"ade-{first}"
        elif batch[0]["cached_id"]:
            yield cache.h[[cache.rows[r["cached_id"]] for r in batch]][:, COLUMNS]
            continue
        else:
            key = hashlib.sha256(json.dumps(batch).encode()).hexdigest()
        path = folder / f"{key}.safetensors"
        if not path.exists():
            if model is None:
                model = nnsight.TransformersModel(MODEL, task="image-text-to-text")
                addresses = [visit_address(model.config.text_config, i) for i in COLUMNS]
            print("Collecting", key[:16])
            if visual:
                pairs = [inputs(model, Image.open(PATCH / f"{i}.png").convert("RGB"), i % 2)
                         for i in range(first, first + BATCH)]
            else:
                pairs = [(model_inputs(model, q), -1) for q in batch]
            states = capture(model, pairs, addresses, False)
            if visual:
                states = states.transpose(1, 2).flatten(0, 1)
            count = BATCH * PATCHES if visual else len(batch)
            if states.shape != (count, len(COLUMNS), 2304) or not states.isfinite().all():
                raise ValueError(f"Invalid states for {key}")
            tmp = path.with_suffix(".tmp")
            save_file({"h": states.contiguous()}, tmp)
            tmp.replace(path)
        yield load_file(path)["h"]


def dataset(name, split):
    folder = DATA / name
    if not (folder / "images.jsonl").exists():
        if name in ("sft-quick", "sft-medium"):
            build_medium()
        else:
            build(name == "sft")
    rows = [r for r in load(folder / "images.jsonl") if r["split"] == split]
    ids = image_ids(name)
    index = {uid: i for i, uid in enumerate(ids)}
    cache = Activations()
    images = torch.cat(list(collect([dict(image=i) for i in ids], cache)))
    states = images[[index[r["image"]] * PATCHES + r["patch"] for r in rows]]
    del images
    if split == "train":
        text = load(folder / "text.jsonl")
        print(f"{len(text)} text, {len(rows)} image patches")
        states = torch.cat([*collect(text, cache), states])
        rows = text + rows
    return states, rows


def pack(states, rows):
    """Pack only training tensors. Keep variable-length patch labels contiguous."""
    lengths = torch.tensor([len(r["targets"]) for r in rows])
    n = sum("image" not in r for r in rows)
    if not 0 < n < len(rows) or len(states) != len(rows) or lengths.min() < 1:
        raise ValueError("Expected labelled text and image states")
    if any(("image" in r) != (i >= n) or r.get("split", "train") != "train"
           for i, r in enumerate(rows)):
        raise ValueError("Expected training text followed by training images")
    return dict(states=states.contiguous(), lengths=lengths, text_count=torch.tensor(n),
                labels=torch.tensor([t for r in rows for t in r["targets"]]))


def private_url(api, repo, path, digest):
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from urllib.parse import urlsplit

    if not api.dataset_info(repo).private:
        raise ValueError(f"Refusing to cache training data in public dataset {repo}")
    filename = f"{digest}.safetensors"
    if not api.file_exists(repo, filename, repo_type="dataset"):
        print(f"Uploading {path.stat().st_size / 1e6:.1f} MB to private dataset {repo}")
        api.upload_file(path_or_fileobj=path, path_in_repo=filename, repo_id=repo, repo_type="dataset")
    url = hf_hub_url(repo, filename, repo_type="dataset")
    link = get_hf_file_metadata(url, token=True).location
    parsed = urlsplit(link)
    if parsed.scheme != "https" or not parsed.query or parsed.hostname == "huggingface.co":
        raise RuntimeError("The Hub did not return a signed file download link")
    return link


def train(name, steps=500, seed=42, lr=0.001, width=256):
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from huggingface_hub import HfApi
    import nnsight

    torch.set_num_threads(4)
    api = HfApi(token=True)
    repo = api.whoami()["name"] + "/inkling-sft-cache"
    api.create_repo(repo, private=True, repo_type="dataset", exist_ok=True)
    with TemporaryDirectory() as temp:
        path = Path(temp) / "train.safetensors"
        save_file(pack(*dataset(name, "train")), path)
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        link = private_url(api, repo, path, digest)
    print(f"Training {name} on NDIF for {steps} steps")
    model = nnsight.TransformersModel(MODEL, task="image-text-to-text")
    weights = fit(model, link, digest, steps, seed, lr, width)
    folder = OUT / name
    folder.mkdir(exist_ok=True, parents=True)
    tmp = folder / "lens.tmp"
    save_file(weights, tmp)
    tmp.replace(folder / "lens.safetensors")
    print(f"Saved residual MLP. Run ./benchmark {name}")


def restore(name):
    path = OUT / name / "lens.safetensors"
    if not path.exists():
        raise SystemExit(f"Run ./train {name} first")
    state = load_file(path)
    lens = Lens(state["net.0.weight"].shape[0])
    lens.load_state_dict(state)
    return lens.eval()
