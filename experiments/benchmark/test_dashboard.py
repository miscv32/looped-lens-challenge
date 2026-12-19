import json
import tempfile
import unittest
from pathlib import Path

from experiments.benchmark.dashboard import build


class DashboardTests(unittest.TestCase):
    def test_completed_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / "unfinished").mkdir()
            self.assertIn("No completed runs", build(output).read_text())
            for name, dataset, score in (("a", "one", .2), ("b", "one", .8), ("c", "two", .9)):
                folder = output / name
                folder.mkdir()
                result = dict(score=score, passed=round(score * 10), n=10)
                card = dict(run=dict(experiment=name, visits=[1], dataset_sha256=dataset,
                                     judge_model="local-exact"), overall=result,
                            families={"test_family": dict(result, weight=1)})
                (folder / "score.json").write_text(json.dumps(card))
            page = build(output).read_text()
            self.assertEqual(page.count("<table>"), 2)
            self.assertLess(page.index("b/score.json"), page.index("a/score.json"))
            self.assertIn("8/10 passed", page)
            self.assertNotIn("unfinished", page)
