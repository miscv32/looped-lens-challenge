from collections import Counter

import pytest
import torch

from experiments.language.probe import VISITS, predict, report, sample


def test_sample_balanced_and_disjoint():
    records = [dict(locale=locale, partition=split, utt=f"example text {i}")
               for locale in ("en-US", "fr-FR", "fr-CA")
               for split in ("train", "test") for i in range(10)]
    rows = sample(records, 4, 2)
    assert rows == sample(records, 4, 2)
    counts = Counter((r["language"], r["split"], r["chat"]) for r in rows)
    assert len(counts) == 8
    for (lang, split, chat), n in counts.items():
        assert n == (2 if split == "train" else 1)
    for lang in ("en", "fr"):
        assert len({r["model_input"].split("example text ")[1].split("<")[0]
                    for r in rows if r["language"] == lang}) == 6


def test_shared_head_and_visit_centering():
    weights = dict(center=torch.zeros(len(VISITS), 2), weight=torch.eye(2), bias=torch.zeros(2))
    weights["center"][-1] = torch.tensor([1., -1.])
    h = torch.eye(2).to(torch.bfloat16)
    assert torch.equal(predict(h, 43, weights), torch.eye(2))
    assert predict(h[0], 47, weights).argmax().item() == 1
    with pytest.raises(ValueError):
        predict(h, 42, weights)
    result = report("test", h[:, None].expand(-1, 5, -1), torch.arange(2), weights, ["en", "fr"])
    assert result["accuracy"] == [1, 1, 1, 1, 0.5]
    assert result["by_language"]["fr"] == [1] * 5
