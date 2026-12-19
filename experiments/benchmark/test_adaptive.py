from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments.benchmark import adaptive


def test_document_counts_and_flags():
    tokens = [" A", "a", "rare", " 42", "!"]
    tokenizer = SimpleNamespace(decode=lambda ids: tokens[ids[0]],
                                encode=lambda text, **kwargs: text)
    codes = adaptive.features(tokenizer, len(tokens), [[0, 0, 1], [1, 2]])
    assert codes.tolist() == [0, 0, 4, 75, -1]


def test_shared_projection_and_gate(tmp_path):
    class Norm:
        device = "cpu"

        def __call__(self, x):
            return x

    model = SimpleNamespace(session=lambda **kwargs: nullcontext(),
                            model=SimpleNamespace(language_model=SimpleNamespace(norm=Norm())),
                            lm_head=lambda x: x.clone(), logit_softcap=lambda x: x)
    logits = torch.zeros(2, 1, 33)
    logits[:, :, 0] = 1
    logits[:, :, 1] = .5
    logits[:, :, 2] = 100
    logits[1, :, 1] = -10
    flags = torch.zeros(33, dtype=torch.int8)
    flags[1], flags[2], flags[3] = 64, -1, 60
    with patch("nnsight.save", side_effect=lambda x: x) as save:
        variants = [adaptive.decode_variant(model, logits, flags, v, tmp_path, "rev")
                    for v in adaptive.VARIANTS]
        save.assert_called_once()
    assert [x[:, 0, 0].tolist() for x in variants] == [[3, 3], [1, 0], [1, 3]]
    assert all(2 not in x for x in variants)


def test_uncapped_sweep(tmp_path):
    import numpy as np
    from math import log

    freq = dict(docs=np.array([214670]), df=np.full(33, 214670),
                numeric=np.zeros(33, dtype=bool), keep=np.ones(33, dtype=bool))
    freq["df"][:3] = [0, 1, 2]
    freq["numeric"][1] = True
    freq["keep"][2] = False
    codes = adaptive.pile_codes(freq)
    assert codes[:3].tolist() == [123, 128 + round(10*log(214671/2)), 255]

    class Norm:
        device = "cpu"

        def __call__(self, x):
            return x

    model = SimpleNamespace(session=lambda **kwargs: nullcontext(),
                            model=SimpleNamespace(language_model=SimpleNamespace(norm=Norm())),
                            lm_head=lambda x: x.clone(), logit_softcap=lambda x: x)
    logits = torch.zeros(1, 1, 33)
    logits[0, 0, :4] = torch.tensor([0., -20., 100., 2.])
    with patch("nnsight.save", side_effect=lambda x: x) as save:
        rows = [adaptive.decode_variant(model, logits, codes, v, tmp_path, "rev")
                for v in adaptive.SWEEP]
        save.assert_called_once()
    assert [r[0, 0, 0].item() for r in rows] == [3, 3, 0, 0]
    assert all(2 not in r for r in rows)
