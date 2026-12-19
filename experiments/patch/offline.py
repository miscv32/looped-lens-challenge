"""Fit visual readouts locally, using only the cached patch-zero split."""
import json
import time
from itertools import batched

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from experiments.activations.loader import DATA as TEXT
from experiments.patch.probe import BATCH, DATA, FAMILIES, split_images, targets
from experiments.patch.zero import metrics
from submission.lenses import _patch_features

BASE = DATA / "zero-442" / "patch-v1.safetensors"
ROUTER = "task-v1"


def training_data():
    meta = json.loads((TEXT / "metadata.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(meta["model"], revision=meta["revision"], local_files_only=True)
    ids, (train, val, _) = split_images(False, zero=True)
    rows = json.loads((DATA / "labels.json").read_text())
    labels = targets(tokenizer, [rows[i][1] for i in ids], train)
    states = []
    for batch in batched(ids, BATCH):
        path = DATA / f"batch-{batch[0]}.safetensors"
        if not path.exists():
            path = DATA / f"zero-{batch[0]}.safetensors"
        states.append(load_file(path)["h"][0].flatten(0, 1))
    return ids, torch.cat(states), labels, train, val


def network(width, outputs):
    return nn.Sequential(nn.Linear(width, 384), nn.LayerNorm(384), nn.GELU(),
                         nn.Dropout(0.35), nn.Linear(384, outputs))


def neural(x, y, train, val, palette=False):
    model = network(x.size(1), y.size(1))
    criterion = F.cross_entropy if palette else F.binary_cross_entropy_with_logits
    with torch.no_grad():
        prior = y[train].mean(0).clamp(.001, .999)
        model[-1].bias.copy_(prior.log() if palette else prior.logit())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    best = float("inf")
    for epoch in range(24):
        model.train()
        for batch in train[torch.randperm(len(train))].split(256):
            a = torch.rand(len(batch), 1).square() * .4
            def mix(t):
                return torch.lerp(t[batch], t[batch.roll(1)], a)
            loss = criterion(model(x[batch]), y[batch]) if palette else criterion(model(mix(x)), mix(y))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            error = criterion(model(x[val]), y[val]).item()
        if error < best:
            best = error
            weights = {k: t.clone() for k, t in model.state_dict().items()}
        print(f"Epoch {epoch+1} validation loss {error:.6f}")
    return weights


def scores(name, h, weights):
    x = _patch_features(h, weights["center"]) * h.shape[-1] ** .5
    if name == "patch-auction":
        return calibrate(base_scores(x, weights), weights)
    if name in ("patch-mixup", "patch-palette"):
        z = F.linear(x, weights["0.weight"], weights["0.bias"])
        z = F.layer_norm(z, (z.size(-1),), weights["1.weight"], weights["1.bias"])
        logits = F.linear(F.gelu(z), weights["4.weight"], weights["4.bias"])
        if name == "patch-palette":
            result = base_scores(x, weights)
            start = len(weights["object"])
            result[..., start:start + len(weights["colour"])] = logits
            return result
        return logits
    if name == "patch-quadratic":
        return gaussian_scores(x, weights)
    raise ValueError(name)


def train(name):
    start = time.monotonic()
    torch.set_num_threads(5)
    torch.manual_seed(42)
    ids, h, labels, train, val = training_data()
    y = torch.cat([item[2] for item in labels.values()], 1)
    center = F.normalize(h[train].float(), dim=-1).mean(0)
    x = _patch_features(h, center) * h.shape[-1] ** .5
    if name == "patch-mixup":
        weights = neural(x, y, train, val)
    elif name == "patch-quadratic":
        weights = quadratic(x, y, train, val)
    elif name in ("patch-palette", "patch-auction"):
        weights = baseline(labels, center)
        if name == "patch-palette":
            distribution = histograms(ids, labels["colour"][0], train, val)
            weights.update(neural(x, distribution, train, val, palette=True))
        else:
            weights.update(fit_auction(base_scores(x[val], weights), y[val], y[train], labels))
    else:
        raise ValueError(name)
    weights["center"] = center
    weights.update({key: item[1] for key, item in labels.items()})
    pred = readout(name, h[val], weights)
    if not all(torch.isfinite(v).all() for v in weights.values()):
        raise ValueError("Non-finite decoder parameters")
    validation = {}
    for family, (_, tokens, truth) in labels.items():
        hits = (pred[..., None] == tokens).any(1)
        validation[family] = metrics(hits, truth[val])
    folder = DATA / name
    folder.mkdir(exist_ok=True)
    save_file({k: v.contiguous() for k, v in weights.items()}, folder / "decoder.safetensors")
    report = dict(experiment=name, router=ROUTER, validation=validation, seed=42,
                  calibrated_on_validation=name == "patch-auction",
                  seconds=round(time.monotonic() - start, 2))
    (folder / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


def quadratic(x, y, train, val):
    """Gaussian class densities in a whitened subspace, shrunk toward identity."""
    cov = x[train].T @ x[train] / len(train)
    eig, axes = torch.linalg.eigh(cov)
    projection = axes[:, -128:] / eig[-128:].sqrt()
    z = x @ projection
    positives = [z[train][col.bool()] for col in y[train].T]
    means = torch.stack([p.mean(0) for p in positives])
    covariance = torch.stack([torch.cov(p.T) for p in positives])
    prior = y[train].mean(0).log()
    eye = torch.eye(z.shape[1])
    best = float("inf")
    for shrink in (10, 50, 200, 800):
        fraction = y[train].sum(0) / (y[train].sum(0) + shrink)
        sigma = torch.lerp(eye, covariance, fraction[:, None, None])
        precision = torch.linalg.inv(sigma)
        # Drop the common -||z||²/2 term from every class.
        linear = (precision @ means.unsqueeze(-1)).squeeze(-1)
        params = dict(projection=projection, quadratic=(eye - precision) * .5,
                      linear=linear, bias=prior - .5 * (sigma.logdet() + (linear * means).sum(1)))
        logits = gaussian_scores(x[val], params)
        error = F.cross_entropy(logits, y[val]).item()
        print("Shrinkage", shrink, "validation loss", error)
        if error < best:
            weights, best = params, error
    return weights


def gaussian_scores(x, weights):
    z = x @ weights["projection"]
    return F.linear(z, weights["linear"], weights["bias"]) + torch.einsum(
        "...i,kij,...j->...k", z, weights["quadratic"], z)


def baseline(labels, center):
    base = load_file(BASE)
    params = {}
    for family, (_, tokens, _) in labels.items():
        prefix = f"zero.{family}."
        if not torch.equal(tokens, base[family]) or not torch.allclose(center, base[prefix + "center"], atol=1e-6):
            raise ValueError("Incompatible patch-zero bundle")
        params[family + ".weight"] = base[prefix + "weight"] / center.numel() ** .5
        params[family + ".bias"] = base[prefix + "bias"]
    return params


def base_scores(x, weights):
    return torch.cat([F.linear(x, weights[f + ".weight"], weights[f + ".bias"]) for f in FAMILIES], -1)


def histograms(ids, vocab, train, val):
    from PIL import Image
    from experiments.patch.dataset import COLOURS, PATCHES, colour_bins
    indices = [COLOURS.index(c) for c in vocab]
    result = torch.zeros(len(ids), PATCHES, len(vocab))
    for i in (torch.cat((train, val)) // PATCHES).unique().tolist():
        with Image.open(DATA / f"{ids[i]}.png") as image:
            pixels = torch.from_numpy(colour_bins(image))
        result[i] = torch.stack([torch.bincount(row, minlength=len(COLOURS)) for row in pixels])[:, indices]
    return F.normalize(result.flatten(0, 1), p=1, dim=-1)


def calibrate(raw, weights):
    # Map each family's scores and label frequencies to comparable log odds.
    return raw * weights["slope"] + weights["offset"]


def fit_auction(raw, truth, training, labels):
    family = torch.cat([torch.full((len(v[1]),), i) for i, v in enumerate(labels.values())])
    prior = training.mean(0).logit()
    params = nn.Parameter(torch.zeros(len(labels), 3))
    optimizer = torch.optim.LBFGS([params], max_iter=80, line_search_fn="strong_wolfe")

    def coefficients():
        a, b, c = params[family].T
        return dict(slope=a, offset=b + c * prior)

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(calibrate(raw, coefficients()), truth)
        loss.backward()
        return loss

    optimizer.step(closure)
    return {k: v.detach() for k, v in coefficients().items()}


def readout(name, h, weights):
    logits = scores(name, h, weights)
    tokens = [weights[f] for f in FAMILIES]
    if name == "patch-auction":
        return torch.cat(tokens)[logits.topk(10).indices]
    groups = logits.split([len(t) for t in tokens], -1)
    ranked = [t[g.topk(k).indices] for t, g, k in zip(tokens, groups, FAMILIES.values())]
    return torch.stack([r[..., i] for i in range(max(FAMILIES.values()))
                        for r in ranked if i < r.size(-1)], -1)
