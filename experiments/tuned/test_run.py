from unittest.mock import patch
from contextlib import nullcontext
from types import SimpleNamespace

import nnsight
import torch

from experiments.tuned.run import fit


@patch.object(nnsight, "save", lambda x: x)
def test_fit():
    # A two-token teacher prefers the opposite token at the first position.
    h = torch.eye(2).unsqueeze(0)
    head = torch.nn.Linear(2, 2, bias=False)
    head.requires_grad_(False)
    head.weight.copy_(torch.eye(2))
    layer = SimpleNamespace(inputs=((h,), {}))
    language = SimpleNamespace(layers=[layer], norm=torch.nn.Identity())
    model = SimpleNamespace(
        model=SimpleNamespace(language_model=language),
        session=lambda remote: nullcontext(),
        trace=lambda inputs: nullcontext(SimpleNamespace(iter=[[0]])),
        output=SimpleNamespace(logits=torch.cat([-h[:, :1], h[:, 1:]], dim=1)), logit_softcap=torch.nn.Identity(), lm_head=head,
    )
    params, history = fit(model, torch.tensor([[0, 1]] * 4), [(0, 0)], 3, 0.1, False)
    # Only the first position differs. It contributes exactly half the token KL.
    expected = torch.nn.functional.kl_div(h.log_softmax(-1), model.output.logits.softmax(-1), reduction="sum") / 2
    torch.testing.assert_close(torch.tensor(history[0][0]), expected)
    assert history[-1][0] < history[-1][1] == history[0][0]
    assert torch.count_nonzero(params[0]) > 0
    assert torch.equal(head.weight, torch.eye(2))

    # Repeat the same pair across the 128-position boundary. There must still
    # be one optimizer update per row, with the same mean loss and gradients.
    layer.inputs = ((h.repeat(1, 257, 1),), {})
    model.output.logits = model.output.logits.repeat(1, 257, 1)
    repeated, losses = fit(model, torch.tensor([[0, 1] * 257] * 4), [(0, 0)], 3, 0.1, False)
    torch.testing.assert_close(repeated, params)
    torch.testing.assert_close(torch.tensor(losses[-1]), torch.tensor(history[-1]))


def test_disjoint_packed_windows(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from experiments.tuned.run import windows

    path = tmp_path / "pile.parquet"
    texts = [f"Q{i}" for i in range(1, 41)]
    pq.write_table(pa.table({"text": texts * 2}), path)
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens:
                                [int(text[1:])] * 2, eos_token_id=0)
    with patch("huggingface_hub.hf_hub_download", return_value=path):
        rows = windows(tokenizer, 18, 2, 6, 0)
        assert torch.equal(rows, windows(tokenizer, 18, 2, 6, 0))
    assert rows.shape == (20, 6)
    assert rows[:, 2::3].eq(0).all()
    assert rows[:, ::3].unique().numel() == 40


def test_export_weights():
    from experiments.tuned.run import export_weights
    delta = torch.tensor([[0.1, 0.2], [-0.3, 0.4]])
    bias = torch.tensor([0.3, -0.5])
    x = torch.tensor([2., 3.])
    weights = export_weights([43], [delta, bias])
    actual = torch.nn.functional.linear(x, weights["43.weight"], weights["43.bias"])
    torch.testing.assert_close(actual, x + delta @ x + bias)
