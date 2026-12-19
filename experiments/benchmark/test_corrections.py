import unittest
from unittest.mock import patch

import torch

from experiments.benchmark import tuned
from experiments.tuned import calibrate


class CorrectionTests(unittest.TestCase):
    def test_bias_matches_target_mean_and_frequency_uses_original_projection(self):
        rows = torch.arange(36).reshape(2, 3, 3, 2).float()
        weights = {"43.weight": torch.eye(2) * 2, "44.weight": -torch.eye(2)}
        stats = calibrate.biases(rows, [43, 44], weights)
        for i, v in enumerate([43, 44]):
            states = calibrate.project(rows, i, weights[f"{v}.weight"])
            torch.testing.assert_close(states, rows[:, i].flatten(0, 1) @ weights[f"{v}.weight"].T)
            torch.testing.assert_close(states.mean(0) + stats[f"{v}.bias"], rows[:, -1].mean((0, 1)))

    def test_short_final_batch(self):
        states = torch.arange(362).reshape(181, 2).float()
        with patch.object(calibrate, "sum_logits", lambda model, x: x.sum(0)):
            torch.testing.assert_close(calibrate.mean_logits(None, states), states.mean(0))

    def test_visit_order_and_alpha(self):
        def fake_decode(model, states, k, baseline, alpha):
            return states - alpha * baseline

        states = torch.arange(388).reshape(97, 2, 2).float()
        baselines = torch.tensor([[2., 4.], [6., 8.]])
        with patch.object(tuned, "decode", fake_decode):
            actual = tuned.calibrated_decode(None, states, baselines, .25)
        torch.testing.assert_close(actual, states - .25 * baselines)

    def test_shared_cache_and_resume(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        import hashlib

        tokens = torch.arange(20).reshape(1, 20)
        data = dict(lens="j_lens", model="test", args=dict(
            visits=[17, 29], steps=1, length=20, seed=3, same_position=True),
            tokens_sha256=hashlib.sha256(tokens.numpy().tobytes()).hexdigest())
        weights = {"17.weight": torch.eye(2), "29.weight": -torch.eye(2)}
        model = SimpleNamespace(config=SimpleNamespace(text_config=None), tokenizer=None)
        with (TemporaryDirectory() as tmp,
              patch.object(calibrate, "load_training", return_value=(data, weights, "abc")),
              patch.object(calibrate, "windows", return_value=tokens),
              patch("runner.lens.visit_address", return_value=(17, 0)),
              patch("nnsight.TransformersModel", return_value=model) as constructor,
              patch.object(calibrate, "collect", return_value=torch.ones(1, 3, 1, 2)) as collect,
              patch.object(calibrate, "mean_logits", side_effect=[
                  torch.ones(3), RuntimeError("interrupted"), torch.zeros(3)]) as decode):
            source = Path(tmp)
            for name in ("run.json", "lens.safetensors"):
                (source / name).touch()
            calibrate.calibrate(source, "jlens-bias")
            decode.assert_not_called()
            self.assertEqual(collect.call_args.args[-2:], (19, 20))
            with self.assertRaises(RuntimeError):
                calibrate.calibrate(source, "jlens-freq")
            calibrate.calibrate(source, "jlens-freq")
            self.assertEqual(decode.call_count, 3)
            collect.assert_called_once()
            constructor.reset_mock()
            for kind in calibrate.TRAIN_NAMES:
                calibrate.calibrate(source, kind)
                stats = calibrate.load_calibration(source, data, "abc", kind)
                self.assertEqual(len(stats), 4)
            constructor.assert_not_called()
            with self.assertRaisesRegex(ValueError, "Stale"):
                calibrate.load_calibration(source, data, "changed", "jlens-bias")

    def test_source_routing(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from experiments.tuned import run

        with TemporaryDirectory() as tmp, patch.object(calibrate, "calibrate") as prepare:
            root = Path(tmp)
            with patch.object(run, "OUT", root), patch("sys.argv", ["train", "jlens-bias"]):
                run.main()
                prepare.assert_called_once_with(root / "jlens-v2", "jlens-bias")
            with patch.object(run, "OUT", root), patch("sys.argv", [
                    "train", "jlens-freq", "--source", "jlens-v5"]):
                run.main()
                prepare.assert_called_with(root / "jlens-v5", "jlens-freq")
