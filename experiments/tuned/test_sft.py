"""Check data alignment and inference without running an optimizer."""
import torch
from safetensors.torch import save_file

from experiments.activations.loader import blocks
from experiments.benchmark.sft import predict
from experiments.tuned import sft


@torch.no_grad()
def test_readout(tmp_path, monkeypatch):
    monkeypatch.setattr(sft, "OUT", tmp_path)
    folder = tmp_path / "sft"
    folder.mkdir()
    lens = sft.Lens(width=12)
    decoder = torch.ones(2304), torch.randn(40, 2304)
    save_file(lens.state_dict(), folder / "lens.safetensors")
    h = torch.randn(48, 2304, dtype=torch.bfloat16)
    result = predict(sft.restore("sft"), h[None, sft.COLUMNS], decoder)
    assert result.shape == (1, 5, 10)
    for i, v in enumerate(sft.VISITS):
        torch.testing.assert_close(result[0, i], lens.read(h[v], blocks(h, v), v, decoder))
    assert result.min() >= 0 and result.max() < 40
    torch.testing.assert_close(result[0, 0], (decoder[1] @ h[43].float()).topk(10).indices)


def test_patch_order(tmp_path, monkeypatch):
    monkeypatch.setattr(sft, "PATCH", tmp_path)
    monkeypatch.setattr(sft, "DATA", tmp_path)
    h = torch.arange(48 * 12 * 16).reshape(48, 12, 16, 1)
    save_file({"h": h}, tmp_path / "batch-24.safetensors")
    x, = sft.collect([dict(image=i) for i in range(24, 36)], None)
    assert x.shape == (192, 9, 1)
    torch.testing.assert_close(x[5*16 + 3], h[sft.COLUMNS, 5, 3])


def test_cli(monkeypatch):
    import sys
    from experiments.benchmark import run as benchmark, sft as replay
    from experiments.tuned import run as train

    monkeypatch.setattr(sft, "train", lambda **kwargs: kwargs)
    monkeypatch.setattr(sys, "argv", ["train", "sft-medium", "--steps", "50"])
    assert train.main() == dict(name="sft-medium", steps=50)
    monkeypatch.setattr(sys, "argv", ["train", "sft-quick"])
    assert train.main() == dict(name="sft-quick", steps=150)
    monkeypatch.setattr(replay, "run", lambda name: name)
    monkeypatch.setattr(sys, "argv", ["benchmark", "sft-large"])
    assert benchmark.main() == "sft-large"


def test_private_cache(monkeypatch, tmp_path):
    import hashlib
    import io
    from types import SimpleNamespace
    from unittest.mock import Mock
    import huggingface_hub
    import pytest
    from experiments.tuned import sft_remote

    rows = [dict(targets=[1]), dict(image=4, split="train", targets=[2, 5])]
    x = torch.randn(2, 9, 8)
    path = tmp_path / "data.safetensors"
    save_file(sft.pack(x, rows), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    api = Mock()
    api.dataset_info.return_value.private = False
    with pytest.raises(ValueError, match="public"):
        sft.private_url(api, "me/cache", path, digest)
    api.upload_file.assert_not_called()
    api.dataset_info.return_value.private = True
    api.file_exists.return_value = False
    link = "https://cdn.example.org/cache?signature=temporary"
    monkeypatch.setattr(huggingface_hub, "get_hf_file_metadata", lambda *a, **kw: SimpleNamespace(location=link))
    assert sft.private_url(api, "me/cache", path, digest) == link
    api.upload_file.assert_called_once()
    monkeypatch.setattr(sft_remote.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(path.read_bytes()))
    data = sft_remote.read_cache(link, digest)
    torch.testing.assert_close(x, data["states"])
    assert data["labels"].tolist() == [1, 2, 5] and data["text_count"].item() == 1
    with pytest.raises(ValueError, match="digest"):
        sft_remote.read_cache(link, "bad")
    rows[1]["split"] = "test"
    with pytest.raises(ValueError, match="training"):
        sft.pack(x, rows)


def test_medium_batches():
    ids = sft.image_ids("sft-medium")
    assert len(ids) == len(set(ids)) == 384
    assert set(sft.image_ids("sft")) <= set(ids) <= set(sft.image_ids("sft-large"))
    for start in range(0, len(ids), 12):
        first = ids[start]
        assert first % 12 == 0 and ids[start:start+12] == list(range(first, first+12))
