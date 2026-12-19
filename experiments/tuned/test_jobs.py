from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import torch

from experiments.tuned.jobs import fit_jobs


def synthetic(repo, rows, addresses, batch):
    return [torch.eye(2) * (float(rows.mean()) + offset) for offset in range(len(addresses))]


def unexpected(*args):
    raise AssertionError("Recomputed a saved job")


def fail_last(repo, rows, addresses, batch):
    if len(rows) == 1:
        raise ValueError("simulated failure")
    return synthetic(repo, rows, addresses, batch)


class JobTests(unittest.TestCase):
    def test_resume_and_weighted_mean(self):
        data = dict(model="fake", args=dict(name="jlens-test", visits=[17, 29], dim_batch=4))
        tokens = torch.arange(5).reshape(5, 1)
        with TemporaryDirectory() as tmp:
            args = (Path(tmp), data, tokens, [(17, 0), (17, 1)], 2)
            with self.assertRaisesRegex(ValueError, "simulated failure"):
                fit_jobs(*args, jobs=2, width=2, fit=fail_last)
            log, = Path(tmp).rglob("*.error.log")
            self.assertEqual(log.name, "windows-4-5.error.log")
            self.assertIn("ValueError: simulated failure", log.read_text())
            self.assertEqual(len(list(Path(tmp).rglob("*.safetensors"))), 2)
            fit_jobs(*args, jobs=1, width=2, fit=synthetic)
            result = fit_jobs(*args, jobs=2, width=2, fit=unexpected)
            for i, matrix in enumerate(result):
                torch.testing.assert_close(matrix, torch.eye(2) * (2+i))


class PositionTests(unittest.TestCase):
    def test_final_position_excludes_cross_token_derivatives(self):
        from experiments.tuned.jlens import position_bounds

        # The previous position contributes 7 to the derivative of the next.
        x = torch.zeros(20, requires_grad=True)
        y = 3 * x + 7 * torch.nn.functional.pad(x[:-1], (1, 0))
        for same, expected in [(True, 3.), (False, 3. + 14./3)]:
            first, end = position_bounds(len(x), same)
            grad, = torch.autograd.grad(y[first:end].sum(), x, retain_graph=True)
            self.assertAlmostEqual(grad[first:end].mean().item(), expected, places=5)
        self.assertEqual(position_bounds(128, True), (127, 128))

    def test_same_position_checkpoint(self):
        from unittest.mock import Mock, patch
        from experiments.tuned.jobs import save_part

        data = dict(model="fake", args=dict(visits=[43], dim_batch=16, same_position=True))
        fit = Mock(return_value=[torch.eye(2)])
        with TemporaryDirectory() as tmp, patch("torch.set_num_threads"):
            save_part(Path(tmp) / "part.safetensors", [0], data, [(19, 0)], 2, fit)
        fit.assert_called_once_with("fake", [0], [(19, 0)], 16, same_position=True)
