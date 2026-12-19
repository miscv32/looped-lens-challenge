"""Package a full-data concept ranker and verify the single-visit inference path locally."""
import argparse

import torch
from safetensors.torch import load_file, save_file

from experiments.router import load_classifier
from experiments.tuned.concept import FOLDS, NAMES, OUT, ROUTER, VISITS, add_background, features, model, prepare, support


def concept_scores(values, ids, layer, weights):
    """Input is a single masked J++ top-1024, ordered by logit."""
    v = values.float()
    rank = torch.arange(1, v.numel() + 1, device=v.device).float().log()
    pieces = [v - v[0], rank, torch.full_like(v, layer - 43)]
    if "stem" in weights:
        mass = (-rank * .5).exp()
        for key in ("group", "stem", "prefix"):
            g = weights[key][ids]
            pieces.extend([support(g, mass) - mass, support(g, torch.ones_like(mass)).log()])
    if "rhyme" in weights:
        rhyme, g = weights["rhyme"][ids], weights["group"][ids]
        for w in (mass, torch.ones_like(mass)):
            pieces.append((support(rhyme, w) - support(g, w)).clamp_min(0).log1p())
        top = weights["lexical"][ids[:32]]
        for col in (1, 2, 3, 4, 5, 6, 12):
            pieces.append(top[:, col].mean().expand_as(v))
    x = torch.cat((torch.stack(pieces, -1), weights["lexical"][ids]), -1)
    if "background" in weights:
        x = torch.cat((x, weights["background"][layer - 43, ids, None]), -1)
    x = ((x - weights["mean"]) / weights["std"]).clamp(-6, 6)
    x = torch.nn.functional.linear(x, weights["0.weight"], weights["0.bias"])
    return torch.nn.functional.linear(torch.nn.functional.silu(x), weights["2.weight"], weights["2.bias"]).squeeze(-1)


@torch.no_grad()
def export(name, c, vocab):
    source = OUT / name
    params = load_file(source / f"{FOLDS}.safetensors")
    x = features(name, c, vocab)
    if "background" in params:
        x = add_background(x, c["indices"].long(), params["background"])
    ref = model(x.size(-1))
    ref.load_state_dict({k: params[k] for k in ref.state_dict()})
    expected = ref(((x - params["mean"]) / params["std"]).clamp(-6, 6)).squeeze(-1)
    keys = ["lexical"]
    if name != "concept-grammar":
        keys.extend(["group", "stem", "prefix"])
    if name == "concept-chorus":
        keys.append("rhyme")
    path = source / f"{name}.safetensors"
    save_file({**params, **load_classifier(ROUTER), **{k: vocab[k] for k in keys}}, path)
    weights = load_file(path)
    for i in range(len(expected)):
        for j, layer in enumerate(VISITS):
            actual = concept_scores(c["values"][i, j], c["indices"][i, j].long(), layer, weights)
            torch.testing.assert_close(actual, expected[i, j], atol=1e-4, rtol=1e-5)
    print(path, path.stat().st_size, "bytes, verified", expected.shape[:2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", choices=NAMES, nargs="+")
    args = parser.parse_args()
    _, c, _, _, _, _, _, _, vocab, _ = prepare()
    for name in args.names:
        export(name, {key: v[::10] for key, v in c.items()}, vocab)
