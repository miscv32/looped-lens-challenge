import unittest

from experiments.dataset.score_eval import WEIGHTS, weighted_card


class WeightTests(unittest.TestCase):
    def test_weights(self):
        groups = [
            {"misspell"}, {"arithmetic_intermediates"},
            {"user_modeling", "association", "poetry"},
            {"chain_intermediates"},
        ]
        for group in groups:
            for family in group:
                self.assertAlmostEqual(WEIGHTS[family], 20 / len(group))
        diagnostic = set(WEIGHTS).difference(*groups)
        for selected, expected in [*((group, 0.204) for group in groups),
                                   (diagnostic, 0.004), (set(WEIGHTS), 0.804)]:
            card = {
                "overall": {},
                "families": {k: {"score": float(k in selected)} for k in WEIGHTS},
            }
            assert weighted_card(card)["overall"]["score"] == expected

    def test_cache_indices_survive_skipping_pairs(self):
        from experiments.benchmark.validate import benchmark_rows

        ids = ["paired_geography-001", "chain-2", "paired_geography-000", "misspell-3"]
        self.assertEqual(benchmark_rows(ids), [1, 3])
