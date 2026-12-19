"""Visit-0 comparison. Select on validation, evaluate once on the held-out split."""
import json

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from experiments.patch.dataset import PATCHES
from experiments.patch.probe import FAMILIES, ridge
from submission.lenses import _colour_features, _patch_features, _patch_readout


def balanced_ridge(x, targets):
    # Each colour is a binary label. Give its positives and negatives
    # equal total weight, with a separate, unpenalized intercept.
    heads = []
    for y in targets.T:
        rate = y.mean()
        if 0 < rate < 1:
            weights = torch.where(y.bool(), 1 / rate, 1 / (1 - rate))
        else:
            weights = None
        heads.append(ridge(x, y[:, None], weights))
    return tuple(torch.cat(values) for values in zip(*heads))


def metrics(hits, truth):
    counts = truth.sum(0)
    correct = (hits * truth).sum(0)
    present = counts > 0
    return dict(recall=(correct.sum() / counts.sum().clamp_min(1)).item(),
                macro_recall=(correct[present] / counts[present]).mean().item() if present.any() else None,
                positives=int(counts.sum()), classes=int(present.sum()))


def compare(h, labels, train, val, test, weights, report, output):
    center = F.normalize(h[train].float(), dim=-1).mean(0)
    x = _patch_features(h, center)
    y = torch.cat([item[2][train] for item in labels.values()], 1)
    linear, bias = ridge(x[train], y)
    report.update(images=dict(train=len(train) // PATCHES, validation=len(val) // PATCHES, test=len(test) // PATCHES),
                  validation={}, deployment={}, test_frequency_baseline={})
    print("Images", report["images"])
    offset = 0
    for family, (_, ids, truth) in labels.items():
        k = min(len(ids), FAMILIES[family])
        end = offset + len(ids)
        candidates = {"ridge": (linear[offset:end], bias[offset:end])}
        offset = end
        if family == "colour":
            balanced = balanced_ridge(x[train], truth[train])
            # Same normalized input and intercept convention. Interpolating
            # parameters gives the score blend with a single inference head.
            for percent in range(10, 100, 10):
                candidates[f"balanced-{percent}%"] = tuple(
                    torch.lerp(a, b, percent / 100) for a, b in zip(candidates["ridge"], balanced)
                )
            candidates["balanced"] = balanced
            candidates["nonlinear"] = ridge(_colour_features(x[train]), truth[train])

        results = {}
        for name, (w, b) in candidates.items():
            features = _colour_features(x[val]) if name == "nonlinear" else x[val]
            top = F.linear(features, w, b).topk(k).indices
            hits = torch.zeros_like(truth[val]).scatter_(1, top, 1)
            results[name] = metrics(hits, truth[val])
            print(f"{family} {name} validation @{k}", results[name])
        best = max(results, key=lambda name: results[name]["recall"])
        report["validation"][family] = results
        report["deployment"][family] = dict(source=0, method=best)
        if best == "nonlinear":
            weights["colour.nonlinear"] = torch.tensor(True)
        w, b = candidates[best]
        prefix = f"zero.{family}."
        weights[prefix + "source"] = torch.tensor(0)
        weights[prefix + "center"] = center.clone()
        weights[prefix + "weight"] = w.clone()
        weights[prefix + "bias"] = b.clone()
        prior = truth[train].sum(0).topk(k).indices
        base = torch.zeros_like(truth[test])
        base[:, prior] = 1
        report["test_frequency_baseline"][family] = metrics(base, truth[test])

    # Visit 42 is unavailable for new images. Measure the decoder separately
    # from task-v1, whose visual head is still included for deployment.
    local = {k: t.item() if k.endswith(".source") else t for k, t in weights.items()}
    pred = _patch_readout(None, h[test, None], 43, local)
    report["test_norm_gate_rate"] = (h[test].float().norm(dim=-1) < 25).float().mean().item()
    for family, (_, ids, truth) in labels.items():
        hits = (pred[..., None] == ids).any(1)
        result = report["deployment"][family]
        result["test"] = metrics(hits, truth[test])
        print(f"{family} {result['method']} test", result["test"],
              "frequency baseline", report["test_frequency_baseline"][family])
    print("Test embedding norm gate rate", report["test_norm_gate_rate"])
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    save_file(weights, output / "patch-v1.safetensors")
    print(output / "patch-v1.safetensors")
