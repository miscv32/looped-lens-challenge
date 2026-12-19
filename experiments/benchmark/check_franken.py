"""Replay the cached Franken candidate IDs against the submission decoder."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from experiments.benchmark.language import inputs, OUT, VISITS
from experiments.benchmark.tuned import translate
from runner.lens import token_strings
from submission import lenses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="Local copy of published jpp.safetensors")
    args = parser.parse_args()
    tokenizer, hidden, cache, ids, practice, _, _, _ = inputs()
    weights = load_file(args.weights)
    groups = weights["groups"].tolist()
    text = token_strings(tokenizer, list(range(len(groups))))
    keys = [tokenizer.decode([i]).strip().lower() for i in range(len(groups))]
    assert lenses._decimal == {i for i, t in enumerate(keys) if t.isdecimal()}
    assert lenses._blank == {i for i, t in enumerate(keys) if not t}
    assert lenses._excluded == set(tokenizer.all_special_ids) | {
        i for i, t in enumerate(keys) if t.startswith("<|") and t.endswith("|>")}
    first = {}
    assert groups == [first.setdefault(key, i) for i, key in enumerate(keys)]
    assert weights["keep"].tolist() == [any(c.isalnum() for c in key) for key in keys]
    for k, v in load_file("experiments/tuned/output/jpp-benchmark-dev/lens.safetensors").items():
        assert torch.equal(weights[k], v), k
    print("Verified vocabulary metadata and affine parameters")
    folder = OUT / "franken-coverage-clean-nolang"
    expected = {}
    for name in ("readouts", "practice"):
        for line in (folder / f"{name}.jsonl").read_text().splitlines():
            row = json.loads(line)
            expected[row["id"]] = row["readouts"]
    inverse = {}
    for i, token in enumerate(text):
        inverse[token] = i if token not in inverse else None
    checked = fallback = 0
    for i, uid in enumerate([*ids, *practice]):
        rows = cache["ids"][i].tolist()
        for j, layer in enumerate(VISITS):
            raw, boosted = rows[5:] if layer == 44 else ([], [])
            actual = lenses._rank(rows[j], cache["indices"][i,j].tolist(), raw, boosted, groups)
            ref = expected[uid][j]
            assert ref["layer"] == layer and len(actual) == 10
            assert [text[t] for t in actual] == ref["tokens"], (uid, layer)
            for t in actual:
                if inverse[text[t]] is not None:
                    assert t == inverse[text[t]]
                    checked += 1
            fallback += layer != 44 and actual[0] in lenses._decimal
    print(f"{len(expected)*5} matching readouts, {checked} unambiguous IDs, {fallback} numeric fallbacks")

    reference = translate(hidden, VISITS, weights)
    single = torch.stack([torch.stack([
        torch.nn.functional.linear(h[v].float(), weights[f"{v}.weight"], weights[f"{v}.bias"])
        for v in VISITS]) for h in hidden]).to(hidden.dtype)
    diff = (reference.float() - single.float()).abs()
    print("BF16 batch vs single differing elements", diff.count_nonzero().item(),
          "of", diff.numel(), "max abs", diff.max().item(),
          "relative L2", (diff.norm()/reference.float().norm()).item())


if __name__ == "__main__":
    main()
