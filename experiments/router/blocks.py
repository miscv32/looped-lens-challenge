"""Compare saved probes on all block-state subsets available to a single call."""
import hashlib
import json
from itertools import combinations

import torch
from safetensors.torch import load_file

from experiments.activations.loader import blocks
from experiments.router.probe import CLASSES, DATA, SIZES, external, predict


def candidates():
    available = {}
    for visit in range(48):
        sources = blocks(torch.arange(48), visit).tolist()
        for count in range(1, len(sources) + 1):
            for subset in combinations(sources, count):
                available.setdefault(subset, []).append(visit)
    return available


def scores(h, rows, weights, sources):
    logits = {(size, v): predict(h[:, v], v, w) for size, w in weights.items() for v in sources}
    masks = {c: torch.tensor([row["label"] == c for row in rows]) for c in CLASSES}

    def evaluate(size, subset, gate=None):
        if gate is None:
            pred = torch.stack([logits[size, v] for v in subset]).mean(0).argmax(-1)
        else:
            visual, text = gate
            pred = logits[text][:, 1:].argmax(-1) + 1
            pred[logits[visual].argmax(-1) == 0] = 0
        recall = {c: (pred[mask] == i).float().mean().item()
                  for i, (c, mask) in enumerate(masks.items()) if mask.any()}
        return dict(balanced_accuracy=sum(recall.values()) / len(recall), recall=recall)
    return evaluate


def main():
    torch.set_num_threads(4)
    raw = (DATA / "rows.json").read_bytes()
    folder = DATA / hashlib.sha256(raw).hexdigest()[:16]
    held = load_file(folder / "test.safetensors")["h"]
    rows = [r for r in json.loads(raw) if r["split"] == "test"]
    cached = external()
    if cached is None:
        raise SystemExit("Missing cached evaluation activations")
    subsets = candidates()
    sources = sorted({v for subset in subsets for v in subset})
    results = []
    weights = {}
    for size in SIZES:
        path = "probe.safetensors" if size == SIZES[-1] else f"probe-{size}.safetensors"
        weights[size] = load_file(folder / path)
    local = scores(*cached, weights, sources)
    test = scores(held, rows, weights, sources)
    for subset, visits in subsets.items():
        for size in SIZES:
            results.append(dict(size=size, sources=subset, visits=visits,
                                cached=local(size, subset), held_out=test(size, subset)))
            if len(subset) == 2:
                for visual, text in (subset, subset[::-1]):
                    for text_size in SIZES:
                        gate = ((size, visual), (text_size, text))
                        results.append(dict(visual=visual, visual_size=size, text=text,
                                            text_size=text_size, visits=visits,
                                            cached=local(size, subset, gate),
                                            held_out=test(size, subset, gate)))
    results.sort(key=lambda r: -r["cached"]["balanced_accuracy"])
    (folder / "blocks.json").write_text(json.dumps(results, indent=2))
    for row in results[:10]:
        print(row)


if __name__ == "__main__":
    main()
