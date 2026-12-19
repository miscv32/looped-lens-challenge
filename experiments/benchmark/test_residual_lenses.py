import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from experiments.benchmark import residual_lenses, run
from runner.lens import load_entry


class ResidualTests(unittest.TestCase):
    def test_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, function in run.PRESETS.items():
                entry = Path(tmp) / name
                run.snapshot(entry, name)
                lens, visits = load_entry(entry / "submission.yaml")
                self.assertEqual(lens, "residual_lenses." + function)
                self.assertEqual(list(visits), [12, 24, 34, 35, 36, 43, 44, 45, 46, 47])

    def test_readouts(self):
        config = SimpleNamespace(hidden_size=16, _attn_implementation="eager")
        def reader(n):
            return Inkling2BlockAttentionResidual(config, n)

        layers = [SimpleNamespace(device="cpu", mlp_input=reader(1)),
                  SimpleNamespace(device="cpu", attention_input=reader(3), mlp_input=reader(1))]
        language = SimpleNamespace(layers=layers, norm=torch.nn.Identity())
        model = SimpleNamespace(model=SimpleNamespace(language_model=language), lm_head=torch.nn.Identity())
        with torch.no_grad(), torch.random.fork_rng():
            torch.manual_seed(42)
            queries = torch.randn(5, 16) * 3
            layers[0].mlp_input.query.copy_(queries[0])
            layers[1].attention_input.query.copy_(queries[1:4])
            layers[1].mlp_input.query.copy_(queries[4])
            for count in (0, 1, 4):
                states = torch.randn(count + 1, 16).bfloat16()
                x = torch.nn.functional.rms_norm(states.float(), (16,), eps=1e-6)
                weights = (queries @ x.T / 4).softmax(-1).mean(0)
                for lens, expected in [(residual_lenses.uniform_attn, x.mean(0)),
                                       (residual_lenses.mean_residual_attn, weights @ x)]:
                    result = lens(model, states[-1], states[:-1], 0)
                    torch.testing.assert_close(result, expected.bfloat16().float().topk(10).indices)
