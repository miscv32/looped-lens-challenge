"""Collect once, compare independent multi-label ridge probes across all visits."""
import json
import random
import time
from collections import Counter
from functools import lru_cache
from itertools import batched, islice
from pathlib import Path

import nnsight
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file, save_file

from experiments.activations.collect import MODEL, capture
from experiments.patch.dataset import COLOURS, PATCHES, examples
from experiments.router import load_classifier
from runner.lens import visit_address
from submission.lenses import PATCH_BUDGET as FAMILIES, _is_patch, _patch_features, _patch_readout

DATA = Path(__file__).parent / "data" / "v1"
BATCH = 12

BLOCKS = [0, 30, 36, 42]


def inputs(model, image, chat):
    token = model.processor.image_token
    prompt = token + "Describe the picture."
    if chat:
        prompt = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                  f"<|message_user|><|content_image|>{token}<|end_message|>"
                  "<|message_user|><|content_text|>What is shown?<|end_message|><|message_model|>")
    tensors = dict(model.processor(text=prompt, images=[image], return_tensors="pt"))
    positions = (tensors["input_ids"][0] == model.processor.image_token_id).nonzero().flatten()
    if len(positions) != PATCHES:
        raise ValueError("Unexpected image grid")
    return tensors, positions.tolist()


def split_images(pilot, zero=False):
    # Filter the full split so a pilot holdout never becomes a training image.
    order = list(range(1536))
    random.Random(42).shuffle(order)
    rng = random.Random(42)
    selected = set(rng.sample(range(512 // BATCH), 16))
    if zero:
        # Keep the pilot and add 24 whole batches from each new shard.
        for shard in (1, 2):
            first = (shard * 512 + BATCH - 1) // BATCH
            selected.update(rng.sample(range(first, (shard + 1) * 512 // BATCH), 24))
    elif not pilot:
        selected = set(range(len(order) // BATCH))
    ids = [i for i in range(len(order)) if i // BATCH in selected]
    local = {i: j for j, i in enumerate(ids)}
    splits = []
    for group in (order[:1200], order[1200:1368], order[1368:]):
        images = torch.tensor([local[i] for i in group if i in local])
        splits.append((images[:, None] * PATCHES + torch.arange(PATCHES)).flatten())
    return ids, splits


def capture_zero(model, pairs):
    # Equal-length prompts allow one batched trace. The vision encoder sees
    # one grid per image, and the language model has not mixed tokens yet.
    positions = pairs[0][1]
    if any(p != positions for _, p in pairs):
        raise ValueError("Misaligned image positions")
    tensors = {k: torch.cat([t[k] for t, _ in pairs]) for k in pairs[0][0]}
    with model.trace(tensors, remote=True) as tracer:
        given = model.model.language_model.layers[0].inputs[0][0]
        result = given[:, positions, :].detach().cpu().save()
        tracer.stop()
    return result.unsqueeze(1)


def collect(model, ids, zero=False):
    addresses = [visit_address(model.config.text_config, i) for i in range(48)]
    manifest = DATA / "labels.json"
    rows = json.loads(manifest.read_text()) if manifest.exists() else []
    if len(rows) <= ids[-1]:
        print("Preparing ADE20K images and labels for the activation cache")
        for i, (name, image, labels) in enumerate(islice(examples(), ids[-1] + 1)):
            if i < len(rows):
                if rows[i][0] != name:
                    raise ValueError("Image order changed in activation cache")
                continue
            image.save(DATA / f"{i}.png")
            rows.append((name, labels))
        if len({name for name, _ in rows}) != len(rows):
            raise ValueError("Duplicate images")
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows))
        tmp.replace(manifest)
    batches = []
    start = time.monotonic()
    collected = 0
    for number, indices in enumerate(batched(ids, BATCH), 1):
        path = DATA / f"batch-{indices[0]}.safetensors"
        if zero and not path.exists():
            path = DATA / f"zero-{indices[0]}.safetensors"
        if not path.exists():
            print(f"NDIF batch {number}/{len(ids)//BATCH} (image {indices[0]})")
            pairs = [inputs(model, Image.open(DATA / f"{i}.png").convert("RGB"),
                            number % 2 if zero else i % 2)
                     for i in indices]
            h = capture_zero(model, pairs) if zero else capture(model, pairs, addresses, False)
            if h.shape != (len(indices), 1 if zero else 48, PATCHES, 2304) or not torch.isfinite(h).all():
                raise ValueError(f"Invalid NDIF batch {h.shape}")
            tmp = path.with_suffix(".tmp")
            save_file({"h": h.transpose(0, 1).contiguous()}, tmp)
            tmp.replace(path)
            collected += 1
            print(f"Saved {path.name}, {(time.monotonic()-start)/collected:.1f} s per new batch")
        cached = load_file(path)["h"]
        batches.append(cached[:1] if zero else cached)
    return [rows[i][1] for i in ids], batches


def targets(tokenizer, rows, train):
    @lru_cache(None)
    def token(word):
        if word.isalpha():
            for form in (" " + word, word):
                ids = tokenizer.encode(form, add_special_tokens=False)
                if len(ids) == 1 and tokenizer.decode(ids).strip() == word:
                    return ids[0]

    encoded = []
    for image in rows:
        for objects, colours, attrs in image:
            nouns = [next((w for w in aliases if token(w) is not None), None) for aliases in objects]
            encoded.append((nouns, colours, attrs))
    result = {}
    used = set()
    for j, family in enumerate(FAMILIES):
        counts = Counter(w for i in train.tolist() for w in set(encoded[i][j]) if w)
        vocab = sorted(w for w, n in counts.items() if n >= 10 and token(w) is not None
                       and w not in used and (family == "colour" or w not in COLOURS))
        if not vocab:
            raise ValueError(f"No usable {family} labels")
        used.update(vocab)
        y = torch.tensor([[w in labels[j] for w in vocab] for labels in encoded], dtype=torch.float)
        result[family] = vocab, torch.tensor([token(w) for w in vocab]), y
        print(f"{family}: {len(vocab)} tokens, {y.sum().item():.0f} positives")
    return result


def fit(x, y):
    center = F.normalize(x.float(), dim=-1).mean(0)
    x = _patch_features(x, center)
    return center, *ridge(x, y)


def ridge(x, y, sample_weight=None):
    if sample_weight is None:
        mean, intercept = x.mean(0), y.mean(0)
    else:
        sample_weight = sample_weight / sample_weight.mean()
        mean = sample_weight @ x / len(x)
        intercept = sample_weight @ y / len(y)
    x = x - mean
    y = y - intercept
    if sample_weight is not None:
        scale = sample_weight.sqrt()[:, None]
        x *= scale
        y *= scale
    gram = x.T @ x
    gram.diagonal().add_(1.0)
    weight = torch.linalg.solve(gram, x.T @ y).T.contiguous()
    return weight, intercept - weight @ mean


def recall(pred, truth):
    positives = truth.sum().item()
    return (pred & truth.bool()).sum().item() / max(positives, 1)


def run(pilot=False, zero=False):
    torch.set_num_threads(4)
    DATA.mkdir(parents=True, exist_ok=True)
    model = nnsight.TransformersModel(MODEL, task="image-text-to-text")
    output = DATA / "zero-442" if zero else DATA / "pilot" if pilot else DATA
    output.mkdir(exist_ok=True)
    ids, (train, val, test) = split_images(pilot, zero)
    rows, batches = collect(model, ids, zero)
    labels = targets(model.tokenizer, rows, train)
    y = torch.cat([item[2] for item in labels.values()], 1)
    weights = {k: v for k, v in load_classifier("task-v1").items() if k.startswith("visual.")}
    weights.update({k: item[1] for k, item in labels.items()})
    report = dict(budget=FAMILIES, vocabulary={k: item[0] for k, item in labels.items()}, validation=[], deployment={})
    baseline = {}
    for family, (_, ids, truth) in labels.items():
        top = truth[train].sum(0).topk(min(len(ids), FAMILIES[family])).indices
        baseline[family] = truth[val][:, top].sum().item() / max(1, truth[val].sum().item())
    report["validation_frequency_baseline"] = baseline
    print("Validation recall for most frequent labels", baseline)
    available = {}

    def states(visit):
        return torch.cat([b[visit] for b in batches]).flatten(0, 1)

    if zero:
        from experiments.patch.zero import compare
        return compare(states(0), labels, train, val, test, weights, report, output)

    for visit in range(48):
        h = states(visit)
        center, weight, bias = fit(h[train], y[train])
        scores = F.linear(_patch_features(h[val], center), weight, bias)
        metrics = {}
        start = 0
        for family, k in FAMILIES.items():
            _, ids, truth = labels[family]
            end = start + len(ids)
            top = scores[:, start:end].topk(min(k, len(ids))).indices
            metrics[family] = recall(torch.zeros_like(truth[val]).scatter_(1, top, 1).bool(), truth[val])
            if visit in BLOCKS or visit >= 43:
                available[visit, family] = center, weight[start:end], bias[start:end]
            start = end
        report["validation"].append(metrics)
        print(f"Visit {visit:2} validation recall", metrics)
        (output / "metrics.json").write_text(json.dumps(report, indent=2))

    for family in FAMILIES:
        best = max(range(48), key=lambda v: report["validation"][v][family])
        score = report["validation"][best][family]
        print(f"{family}: best visit {best}, recall {score:.1%}, baseline {baseline[family]:.1%}")

    blocks = torch.stack([states(v)[test] for v in BLOCKS], 1)
    routed = _is_patch(blocks, weights)
    report["test_patch_route_rate"] = routed.float().mean().item()
    for visit in range(43, 48):
        selected = {}
        for family in labels:
            source = max(BLOCKS + [visit], key=lambda v: report["validation"][v][family])
            selected[family] = source
            prefix = f"{visit}.{family}."
            weights[prefix + "source"] = torch.tensor(-1 if source == visit else BLOCKS.index(source))
            for key, tensor in zip(("center", "weight", "bias"), available[source, family]):
                weights[prefix + key] = tensor.clone()
        local = {k: t.item() if k.endswith(".source") else t for k, t in weights.items()}
        pred = _patch_readout(states(visit)[test], blocks, visit, local)
        metrics = {}
        for family, (_, ids, truth) in labels.items():
            hits = (pred[..., None] == ids).any(1)
            metrics[family] = dict(recall=recall(hits, truth[test]),
                                   routed_recall=recall(hits & routed[:, None], truth[test]),
                                   positives=int(truth[test].sum()))
        report["deployment"][visit] = dict(sources=selected, test=metrics)
        print(visit, selected, metrics)
    print("Test patch route rate", report["test_patch_route_rate"])
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    save_file(weights, output / "patch-v1.safetensors")
    print(output / "patch-v1.safetensors")
