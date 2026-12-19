"""Independent linear ridge classifiers at all 48 Inkling visits."""
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from experiments.activations.loader import Activations, DATA as CACHE
from experiments.language.probe import MODEL, features

DATA = Path(__file__).parent / "data"
CLASSES = ("visual", "numeric", "semantic")
SIZES = (4, 8, 16, 32)


def collect(folder, rows):
    import nnsight
    from experiments.activations.collect import capture
    from experiments.router.dataset import inputs
    from runner.lens import visit_address

    model = nnsight.TransformersModel(MODEL, task="image-text-to-text")
    addresses = [visit_address(model.config.text_config, i) for i in range(48)]
    h = torch.empty(len(rows), 48, 2304, dtype=torch.bfloat16)
    start = time.monotonic()
    for visual, size in ((False, 64), (True, 16)):
        indices = [i for i, r in enumerate(rows) if bool(r["image"]) == visual]
        for offset in range(0, len(indices), size):
            batch = indices[offset:offset+size]
            path = folder / f"batch-{batch[0]}.safetensors"
            if not path.exists():
                print("Collecting", path.name, len(batch), "examples")
                pairs = [inputs(model, DATA, rows[i]) for i in batch]
                states = capture(model, pairs, addresses, False)
                tmp = path.with_suffix(".tmp")
                save_file({"h": states}, tmp)
                tmp.replace(path)
                print(f"Saved {path.name} after {time.monotonic()-start:.1f}s")
            h[batch] = load_file(path)["h"]
    return h


def fit(h, labels):
    # Dual ridge solves 48 small systems of at most 96 x 96.
    center = F.normalize(h.float(), dim=-1).mean(0)
    x = features(h, center).transpose(0, 1)
    mean = x.mean(1)
    x = x - mean[:, None]
    y = F.one_hot(labels, len(CLASSES)).float()
    gram = x @ x.transpose(1, 2)
    alpha = torch.linalg.solve(gram + 0.1 * torch.eye(len(h)), (y - y.mean(0)).expand(48, -1, -1))
    weight = alpha.transpose(1, 2) @ x
    bias = y.mean(0) - (weight @ mean.unsqueeze(-1)).squeeze(-1)
    return dict(center=center, weight=weight, bias=bias)


def predict(h, visit, weights):
    """Return three ridge scores in CLASSES order. Use argmax, not probabilities."""
    return F.linear(features(h, weights["center"][visit]),
                    weights["weight"][visit], weights["bias"][visit])


def evaluate(h, rows, weights):
    labels = torch.tensor([CLASSES.index(r["label"]) for r in rows])
    pred = torch.stack([predict(h[:, v], v, weights).argmax(-1) for v in range(48)], 1)
    correct = pred == labels[:, None]
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["label"], []).append(i)
        if "family" in row:
            groups.setdefault(row["family"], []).append(i)
        else:
            groups.setdefault("chat" if row["chat"] else "plain", []).append(i)
            if row["image"]:
                groups.setdefault("patch" if row["patch"] is not None else "post_image", []).append(i)
    confusion = torch.stack([torch.bincount(labels * 3 + p, minlength=9).reshape(3, 3)
                             for p in pred.T])
    recall = [correct[groups[c]].float().mean(0) for c in CLASSES if c in groups]
    return dict(n=len(rows), balanced_accuracy=torch.stack(recall).mean(0).tolist(),
                confusion=confusion.tolist(), groups={
                    key: dict(n=len(idx), accuracy=correct[idx].float().mean(0).tolist())
                    for key, idx in groups.items()})


def external():
    private = DATA.parents[1] / "dataset/generated/evaluation/private/questions.jsonl"
    if not private.exists() or not (CACHE / "h.safetensors").exists():
        print("Skipping external benchmark (missing evaluation data or cache)")
        return None
    cache = Activations()
    rows = []
    for q in map(json.loads, private.read_text().splitlines()):
        family = q["family"]
        if family in ("arithmetic_intermediates", "chain_intermediates"):
            label = "numeric"
        elif family in ("misspell", "association", "poetry", "user_modeling",
                        "model_multihop", "multihop_multilingual", "paired_geography"):
            label = "semantic"
        else:
            continue
        rows.append(dict(family=family, label=label, id=q["id"]))
    return cache.h[[cache.rows[r["id"]] for r in rows]], rows


def run():
    torch.set_num_threads(4)
    manifest = DATA / "rows.json"
    if not manifest.exists():
        from experiments.router.dataset import prepare
        DATA.mkdir(exist_ok=True)
        manifest.write_text(json.dumps(prepare(DATA), indent=2))
    raw = manifest.read_bytes()
    rows = json.loads(raw)
    folder = DATA / hashlib.sha256(raw).hexdigest()[:16]
    path = folder / "probe.safetensors"
    if not path.exists():
        folder.mkdir(exist_ok=True)
        h = collect(folder, rows)
        labels = torch.tensor([CLASSES.index(r["label"]) for r in rows])
        for size in SIZES:
            idx = [i for c in CLASSES for i in
                   [j for j, r in enumerate(rows) if r["split"] == "train" and r["label"] == c][:size]]
            weights = fit(h[idx], labels[idx])
            save_file(weights, folder / f"probe-{size}.safetensors",
                      metadata={"classes": json.dumps(CLASSES), "model": MODEL})
        test = [i for i, r in enumerate(rows) if r["split"] == "test"]
        save_file({"h": h[test]}, folder / "test.safetensors")
        (folder / "probe-32.safetensors").replace(path)
        print("Saved", path)
    else:
        print("Using saved probe", path)
    holdout = load_file(folder / "test.safetensors")["h"], [r for r in rows if r["split"] == "test"]
    cached = external()
    results = {}
    for size in SIZES:
        weights = load_file(path if size == SIZES[-1] else folder / f"probe-{size}.safetensors")
        results[size] = {}
        for name, data in (("held_out", holdout), ("cached", cached)):
            if data is None:
                continue
            report = evaluate(*data, weights)
            results[size][name] = report
            print(f"{size:2d}/class {name:9} balanced accuracy at visits 43–47",
                  " ".join(f"{x:.1%}" for x in report["balanced_accuracy"][43:]))
    output = folder / "metrics.json"
    output.write_text(json.dumps(dict(classes=CLASSES, results=results), indent=2))
    print(output)
