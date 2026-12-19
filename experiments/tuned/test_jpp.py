from types import SimpleNamespace
from unittest.mock import Mock
import sys

import pytest
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopRMSNorm, Inkling2LoopSoftcappedSwiGLU,
)

from experiments.tuned import jpp, run


def test_norm_forward_and_detached_denominator():
    norm = Inkling2LoopRMSNorm(3)
    x = torch.tensor([[2., -3., 0.]], requires_grad=True)
    y = norm(x)
    out = jpp.norm_rule(norm, (x,), y)
    assert torch.equal(out, y)
    grad, = torch.autograd.grad(out.sum(), x)
    expected = (x.square().mean() + norm.variance_epsilon).rsqrt()
    torch.testing.assert_close(grad, expected.expand_as(x))


def test_softcapped_product():
    act = Inkling2LoopSoftcappedSwiGLU(SimpleNamespace(mlp_gate_softcap=3., mlp_up_softcap=5.))
    gate = torch.tensor([-1., 0., 2.], requires_grad=True)
    up = torch.ones_like(gate, requires_grad=True)
    y = act(gate, up)
    out = jpp.product_rule(act, (gate, up), y)
    assert torch.equal(out, y)
    expected = act.gate_softcap(gate) * gate.detach().sigmoid() * act.up_softcap(up) / 2
    torch.testing.assert_close(torch.autograd.grad(out.sum(), (gate, up)),
                               torch.autograd.grad(expected.sum(), (gate, up)))


def test_mask_before_rank():
    class Tokenizer:
        def __len__(self):
            return 12

        def decode(self, ids):
            return ["é", " 7", *list("abcdefgh"), "?!", " "][ids[0]]

    keep = jpp.semantic_mask(Tokenizer(), 13)
    assert keep.tolist() == [True] * 10 + [False] * 3
    logits = torch.arange(13.).unsqueeze(0)
    assert jpp.margins(logits, torch.tensor([[0]]), keep).item() == 0


@pytest.mark.parametrize("extra", [["--jobs", "0"], ["--windows-per-job", "0"], ["--visits", "42"], ["--steps", "1", "--length", "18"]])
def test_invalid_settings(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["train", "jpp-lens", *extra])
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2


def test_jpp_dispatch_only(monkeypatch, tmp_path):
    import nnsight
    import json
    model = Mock()
    model.config.text_config = SimpleNamespace(loop_layer_index_start=6, loop_layer_index_end=18,
                                             loop_num_passes=3, num_hidden_layers=24)
    monkeypatch.setattr(nnsight, "TransformersModel", Mock(return_value=model))
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(run, "windows", Mock(return_value=torch.zeros(50, 128)))
    stub = Mock(return_value=([torch.eye(2) for _ in range(5)], {"counts": []}))
    monkeypatch.setattr(jpp, "fit_jpp", stub)
    monkeypatch.setattr(sys, "argv", ["train", "jpp-lens"])
    run.main()
    assert stub.call_args.args[2] == [(i, 0) for i in range(19, 24)]
    assert stub.call_args.args[-2:] == (5, 2)
    data = json.loads((tmp_path / "jpp-lens/run.json").read_text())
    assert data["args"]["steps"] == 50 and data["jpp"]["counts"] == []


@pytest.mark.parametrize("chunks", [1, 3])
def test_serialized_expert_edits(chunks):
    import nnsight
    from nnsight.intervention.serialization import dumps, loads

    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = Inkling2LoopRMSNorm(2)
            self.act_fn = Inkling2LoopSoftcappedSwiGLU(
                SimpleNamespace(mlp_gate_softcap=3., mlp_up_softcap=5.))

        def forward(self, x, routes):
            y = torch.cat([self.act_fn(piece, piece) for piece in x.chunk(chunks)])
            return self.norm(y)

    module = Experts()
    model = nnsight.NNsight(module)
    nnsight.register(jpp)
    edit, edit_norm = loads(dumps((jpp.edit_experts, jpp.edit_norm)))
    x = torch.linspace(-2, 2, 12).view(6, 2).requires_grad_()
    expected = module.act_fn.gate_softcap(x) * x.detach().sigmoid() * module.act_fn.up_softcap(x)
    expected = expected * (expected.detach().square().mean(-1, keepdim=True)
                           + module.norm.variance_epsilon).rsqrt()
    with model.trace(x, torch.zeros(6, 1)) as tracer:
        edit(model, tracer)
        edit_norm(model.norm)
        result = model.output.save()
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), x),
                               torch.autograd.grad(expected.sum() / 2, x))


def synthetic_sums(repo, rows, addresses, batch, labels):
    # Every window contributes one value to one of eight experts per visit.
    return [torch.zeros(8).index_add_(0, torch.tensor(ids).long().flatten(),
                                      torch.tensor(rows).float().flatten()).view(8, 1, 1)
            for ids in labels]


def test_parallel_sums_and_resume(tmp_path):
    from experiments.tuned.jobs import run_parts

    values = torch.arange(11).view(-1, 1)
    ids = torch.arange(11).remainder(8)
    labels = torch.stack([ids, ids.flip(0)]).byte().unsqueeze(-1)
    data = dict(model="fake", args=dict(visits=[43, 44], dim_batch=16))
    args = (tmp_path, data, values, [(19, 0), (20, 0)], 4)
    parts = run_parts(*args, 2, 1, synthetic_sums, labels)
    assert run_parts(*args, 1, 1, None, labels) == parts
    for i, visit in enumerate([43, 44]):
        group = labels[i].long().flatten()
        means = jpp.merge_visit(parts, visit, group.bincount(), 1)
        expected = torch.stack([values[group == j].float().mean() for j in range(8)])
        torch.testing.assert_close(means.flatten(), expected)


def test_mixed_development():
    from experiments.tuned.mixed_dev import mixed_development

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return [len(text)] if " " not in text.strip() else list(text.encode())

    prompts, targets, families = mixed_development(Tokenizer(), 0)
    assert len(families) == 6 and set(families.values()) == {16}
    assert len(set(map(tuple, prompts))) == 96
    assert targets.shape == (96, 2)


@pytest.mark.parametrize("name", ["jpp-mixed-dev", "jpp-benchmark-dev"])
def test_mixed_dispatch(monkeypatch, tmp_path, name):
    stub = Mock()
    monkeypatch.setattr(jpp, "fit_mixed", stub)
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", name])
    run.main()
    stub.assert_called_once_with(tmp_path / name)


def test_wide_sweep_path():
    path = jpp.downstream([(6, 0), (17, 0), (17, 1), (17, 2), (20, 0)])
    assert len(path) == 42
    assert path[::12] == [(6, 0), (6, 1), (6, 2), (18, 0)]
    assert path[-1] == (23, 0)
    assert jpp.downstream([(19, 0), (23, 0)]) == [(i, 0) for i in range(19, 24)]


def test_repeated_experts():
    import nnsight

    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.act_fn = Inkling2LoopSoftcappedSwiGLU(
                SimpleNamespace(mlp_gate_softcap=3., mlp_up_softcap=5.))

        def forward(self, x, routes, chunks):
            return torch.cat([self.act_fn(piece, piece) for piece in x.chunk(chunks)])

    class Loop(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = Experts()

        def forward(self, x):
            return torch.stack([self.experts(x, torch.zeros(6, 1), n) for n in (1, 3, 2)])

    module = Loop()
    model = nnsight.NNsight(module)
    x = torch.linspace(-2, 2, 12).view(6, 2).requires_grad_()
    with model.trace(x) as tracer:
        offset = 0
        for run in range(3):
            offset = jpp.edit_experts(model.experts, tracer, run, offset)
        result = model.output.save()
    act = module.experts.act_fn
    expected = act.gate_softcap(x) * x.detach().sigmoid() * act.up_softcap(x)
    torch.testing.assert_close(result, expected.expand_as(result))
    torch.testing.assert_close(torch.autograd.grad(result.sum(), x),
                               torch.autograd.grad(expected.sum() * 1.5, x))


def test_merge_split_jacobian(tmp_path):
    from safetensors.torch import save_file
    parts = []
    x = torch.arange(8 * 4 * 4).view(8, 4, 4).float()
    for window in (1, 2):
        for lo, hi in ((0, 3), (3, 4)):
            path = tmp_path / f"{window}-{lo}.safetensors"
            save_file({"17": (window * x[:, lo:hi]).contiguous()}, path)
            parts.append((path, lo, hi))
    torch.testing.assert_close(jpp.merge_visit(parts, 17, torch.full((8,), 3), 4), x)
