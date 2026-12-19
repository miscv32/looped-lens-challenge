import unittest
from types import SimpleNamespace

import torch

from experiments.activations.loader import blocks
from experiments.benchmark.run import layout


class VisitTests(unittest.TestCase):
    def test_packed_inputs(self):
        config = SimpleNamespace(loop_layer_index_start=6, loop_layer_index_end=18,
                                 loop_num_passes=3, num_hidden_layers=24)
        row = torch.arange(48 * 3).reshape(48, 3)
        physical = [*range(6), *list(range(6, 18)) * 3, *range(18, 24)]
        for visits in ([v] for v in range(48)):
            columns, plan = layout(visits, config)
            packed = row[columns]
            for visit, layer, index, previous in plan:
                self.assertEqual(layer, physical[visit])
                self.assertTrue(torch.equal(packed[index], row[visit]))
                self.assertTrue(torch.equal(packed[previous], blocks(row, visit)))
