import sys
from types import SimpleNamespace
from unittest.mock import Mock

import nnsight
import torch

from experiments.benchmark.tuned import load_training, translate
from experiments.tuned import jlens, run
from experiments.tuned.dashboard import build


def test_jlens_round_trip(tmp_path, monkeypatch):
    config = SimpleNamespace(loop_layer_index_start=6, loop_layer_index_end=18,
                             loop_num_passes=3, num_hidden_layers=24)
    model = Mock()
    model.config.text_config = config
    matrix = torch.zeros(2304, 2304)
    matrix[0, 1] = 3
    stub = Mock(return_value=[matrix])
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(nnsight, "TransformersModel", Mock(return_value=model))
    monkeypatch.setattr(run, "windows", Mock(return_value=torch.zeros(8, 128)))
    monkeypatch.setattr(jlens, "fit_jlens", stub)
    monkeypatch.setattr(sys, "argv", ["train", "jlens-v1", "--visits", "1"])
    run.main()
    run.main()
    stub.assert_called_once()
    data, weights, _ = load_training(tmp_path / "jlens-v1")
    assert data["lens"] == "j_lens"
    assert "validation" not in data["args"]
    assert "jlens-v1" not in build(tmp_path).read_text()
    h = torch.zeros(1, 2, 2304)
    h[0, 1, 1] = 2
    assert translate(h, [1], weights)[0, 0, 0] == 6
