import json
import time

import torch
from safetensors.torch import load_file, save_file

from experiments.tuned import scale


def test_scale_resume(tmp_path, monkeypatch):
    tokens = torch.arange(150).reshape(-1, 1)
    data = dict(args={"name": "jlens-v2"}, base_sha256="test", decoder="jlens-v3")
    weights = {f"{v}.weight": torch.tensor([24.5]) for v in scale.VISITS}
    monkeypatch.setattr(scale, "prepare", lambda: (data, weights, tokens, []))
    monkeypatch.setattr(scale, "OUT", tmp_path)
    monkeypatch.setattr(scale, "WORK", tmp_path)
    monkeypatch.setattr(scale.time, "sleep", lambda _: None)
    calls, evaluations = [], []

    class Process:
        def __init__(self, target, args):
            self.path, self.rows, *_ = args

        def start(self):
            calls.append(int(self.rows[0, 0]))
            save_file({str(v): torch.tensor([float(self.rows.mean())])
                       for v in scale.VISITS}, self.path)

        def is_alive(self):
            return False

        def join(self):
            pass

    monkeypatch.setattr(scale.multiprocessing, "get_context", lambda _: type("Context", (), {"Process": Process}))
    monkeypatch.setattr(scale, "benchmark", lambda name, _: evaluations.append(name))
    for limit in (100, 150):
        monkeypatch.setattr(scale, "LIMIT", limit)
        scale.run(time.monotonic() + 1000)
        folder = tmp_path / f"jlens-v3-scale-{limit}"
        report = json.loads((folder / "run.json").read_text())
        assert report["tokens_sha256"] == scale.digest(tokens[:limit])
        assert report["args"]["steps"] == limit
        assert load_file(folder / "lens.safetensors")["43.weight"].item() == (limit-1)/2
    assert calls == [50, 75, 100, 125]
    assert evaluations == ["jlens-v3-scale-100", "jlens-v3-scale-150"]
