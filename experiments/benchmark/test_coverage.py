from experiments.benchmark.coverage import decode


def row(*items):
    return [*items, *((f"word{i}", -3 - .1*i, False) for i in range(14))]


def test_filter_and_refill():
    candidates = row(("<|content_thinking|>", 3, False), ("reserved", 2, True),
                     ("...", 1, False), (" été", 0, False), ("ÉTÉ", -1, False))
    tokens = decode([dict(layer=44, tokens=["7"])], [candidates])[0]["tokens"]
    assert tokens == ["7", " été"] + [f"word{i}" for i in range(8)]


def test_numeric_gate_preserves_word_order():
    candidates = row(("the", 0, False), ("cat", -.3, False),
                     ("35", -1, False), ("36", -6, False))
    original = [dict(layer=i, tokens=["the"]) for i in (43, 44)]
    a, b = decode(original, [candidates]*2, adjacent=(43,))
    assert a["tokens"][:3] == ["35", "the", "cat"]
    assert "36" not in a["tokens"]
    assert b["tokens"][:2] == ["the", "cat"]


def test_diversity_only_penalizes_weak_repeats_within_question():
    first = row(("top", 0, False), ("repeat", -2, False))
    second = row(("top", 0, False), (" Repeat", -2, False), ("new", -2.2, False))
    lines = [dict(layer=i, tokens=["top"]) for i in (43, 44)]
    assert decode(lines, [first, second], diversity=True)[1]["tokens"][:2] == ["top", "new"]
    assert decode(lines[1:], [second], diversity=True)[0]["tokens"][:2] == ["top", " Repeat"]


def test_no_language_uses_raw_order_and_keeps_numbers():
    from types import SimpleNamespace
    import torch
    from experiments.benchmark.coverage import variants

    cache = dict(indices=torch.arange(12).reshape(1, 1, 12),
                 values=torch.arange(12).reshape(1, 1, 12).float())
    base = [[dict(layer=44, tokens=["7"])]]
    tokenizer = SimpleNamespace(all_special_ids=[11])
    run, = variants(tokenizer, lambda i: f"word{i}", cache, None, base)
    name, strength, read = run
    assert (name, strength) == ("franken-coverage-clean-nolang", 0)
    assert read(0)[0]["tokens"] == ["7"] + [f"word{i}" for i in range(10, 1, -1)]
