import torch

from experiments.benchmark.patch import paired_recall, route
from experiments.patch.offline import ROUTER, readout
from experiments.router import load_classifier
from submission.lenses import _is_patch


def test_registered_route_matches_visual_gate():
    router = load_classifier(ROUTER)
    blocks = torch.randn(12, 4, 2304)
    blocks[:6, 0] *= .1
    assert torch.equal(route(blocks, router), _is_patch(blocks, router))


def test_auction_spends_ten_slots_without_family_quotas():
    weights = dict(center=torch.zeros(3), slope=torch.ones(16), offset=torch.zeros(16))
    for family, start, end in (("object", 0, 10), ("colour", 10, 14), ("attribute", 14, 16)):
        weights[family] = torch.arange(start, end)
        weights[family + ".weight"] = torch.zeros(end - start, 3)
        weights[family + ".bias"] = -weights[family].float()
    h = torch.randn(2, 3)
    expected = torch.arange(10)
    assert torch.equal(readout("patch-auction", h, weights), expected.expand(2, -1))
    assert torch.equal(readout("patch-auction", h[0], weights), expected)


def test_bootstrap_resamples_whole_images():
    truth = torch.ones(32, 1)
    hits = torch.arange(32)[:, None] < 16
    comparison = paired_recall(hits, ~hits, truth)
    assert comparison == dict(delta=0, ci95=[-1, 1])
