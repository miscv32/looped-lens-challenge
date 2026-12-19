import torch

from experiments.tuned.concept import add_background, features, model, support
from experiments.tuned.concept_export import concept_scores


def test_support_is_local_to_visit():
    group = torch.tensor([[4, 2, 4, 4], [2, 4, 2, 1]])
    values = torch.arange(8.).reshape(2, 4)
    assert support(group, values).tolist() == [[5, 1, 5, 5], [10, 5, 10, 7]]


def test_single_visit_scoring():
    torch.manual_seed(42)
    idx = torch.randint(0, 64, (2, 5, 32))
    c = dict(indices=idx, values=torch.randn(idx.shape))
    for name in ("concept-grammar", "concept-echo", "concept-contrast"):
        weights = dict(lexical=torch.randn(64, 19))
        if name != "concept-grammar":
            weights.update({k: torch.randint(0, 10, (64,)) for k in ("group", "stem", "prefix")})
        x = features(name, c, weights)
        if name == "concept-contrast":
            weights["background"] = torch.randn(5, 64)
            x = add_background(x, idx, weights["background"])
        net = model(x.size(-1))
        weights.update(net.state_dict(), mean=torch.zeros(x.size(-1)), std=torch.ones(x.size(-1)))
        ref = net(x.clamp(-6, 6)).squeeze(-1)
        for j in range(5):
            actual = concept_scores(c["values"][0, j], idx[0, j], 43 + j, weights)
            torch.testing.assert_close(actual, ref[0, j])
