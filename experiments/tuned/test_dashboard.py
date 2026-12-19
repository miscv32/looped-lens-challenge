import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.tuned.dashboard import build


class TrainingDashboardTests(unittest.TestCase):
    def test_comparison(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "partial").mkdir()
            self.assertIn("No completed runs", build(out).read_text())
            for name, digest, visit in [("a", "one", 17), ("b", "one", 29), ("c", "two", 17)]:
                folder = out / name
                folder.mkdir()
                run = dict(args=dict(steps=2, length=16, seed=0, validation=1,
                                     visits=[visit], lr=.001),
                           dataset="pile", revision="rev", model="model", tokens_sha256=digest,
                           validation={visit: dict(tuned_kl=3, logit_kl=4)},
                           history=[[5], [2], [3, 4]])
                (folder / "run.json").write_text(json.dumps(run))
            page = build(out).read_text()
            self.assertEqual(page.count("<table>"), 2)
            self.assertEqual(page.count("<td>—</td>"), 2)
            self.assertIn("a/run.json", page)
            self.assertIn("layer 17 · loop 1", page)
            self.assertIn("layer 17 · loop 2", page)
            self.assertIn("+25.0%", page)
            self.assertIn("Training KL from 5.0000 to 2.0000", page)
            self.assertNotIn("partial", page)
