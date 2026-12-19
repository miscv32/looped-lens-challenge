import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.benchmark import run


class TunedTests(unittest.TestCase):
    def test_translation_keeps_visit_order(self):
        h = torch.arange(24).reshape(2, 4, 3).bfloat16()
        weights = {"1.weight": torch.eye(3), "1.bias": torch.ones(3),
                   "3.weight": -torch.eye(3), "3.bias": torch.zeros(3)}
        out = run.translate(h, [1, 3], weights)
        torch.testing.assert_close(out, torch.stack([h[:, 1]+1, -h[:, 3]], 1))

    def test_named_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "benchmark"
            source = root / "training" / "example"
            with (patch.multiple(run, ROOT=root, OUT=out, TRAINING=source.parent),
                  patch("sys.argv", ["benchmark", "example"]),
                  patch.object(run, "evaluate") as evaluate,
                  patch.object(run, "load_training") as load,
                  patch.object(run, "report"), patch.object(run, "snapshot") as snapshot,
                  patch("experiments.benchmark.dashboard.build"),
                  redirect_stderr(StringIO()), redirect_stdout(StringIO())):
                for _ in range(2):
                    with self.assertRaises(SystemExit) as exc:
                        run.main()
                    self.assertEqual(exc.exception.code, 2)
                    self.assertFalse(out.exists())
                    source.mkdir(parents=True, exist_ok=True)
                    (source / "run.json").touch()
                (source / "lens.safetensors").touch()
                card = {"run": {"lens": "tuned_lens"}}
                evaluate.side_effect = [card, dict(score=.5, passed=5, n=10)]
                run.main()
                run.main()
                snapshot.assert_not_called()
                load.assert_called_once_with(source)
                self.assertEqual(evaluate.call_count, 2)
                self.assertTrue(evaluate.call_args.kwargs["practice"])
                self.assertIs(evaluate.call_args.args[2], load.return_value)
                self.assertEqual(json.loads((out / "example/score.json").read_text()),
                                 card)

    def test_distinct_tokens(self):
        tokens = [" Rome", "rome", " ", "Rome", "Paris", " PARIS", "Roma"]
        self.assertEqual(run.distinct_tokens(tokens), [" Rome", "Paris", "Roma"])
        self.assertEqual(run.distinct_tokens(tokens + list("abcdefghijk")),
                         [" Rome", "Paris", "Roma", *"abcdefg"])

    def test_jlens_visit_presets(self):
        from types import SimpleNamespace
        from runner.lens import visit_address

        config = SimpleNamespace(loop_layer_index_start=6, loop_layer_index_end=18,
                                 loop_num_passes=3, num_hidden_layers=24)
        expected = {
            "jlens-v4": [(17, 2), (18, 0), (19, 0)],
            "jlens-v5": [(8, 2), (12, 2), (16, 2)],
            "jlens-v6": [(17, 0), (17, 1), (17, 2)],
        }
        for name, prefix in expected.items():
            visits = run.JLENS_VISITS[name]
            self.assertEqual([visit_address(config, v) for v in visits],
                             prefix + [(20, 0), (21, 0)])
