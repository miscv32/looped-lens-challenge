from experiments.benchmark.franken import combine


def test_numeric_visit():
    rows = combine([[" 12", "word"]] * 5 + [[" 7", "text", "3"], ["7", "8", "9"]])
    assert [r["layer"] for r in rows] == list(range(43, 48))
    assert rows[1]["tokens"] == [" 7", "8", "3", "9", "word"]
    assert all(r["tokens"] == ["word"] for r in rows if r["layer"] != 44)


def test_gate_uses_raw_read_only():
    rows = combine([["1", "two"]] * 5 + [["abc1"], ["2"]])
    assert all(r["tokens"] == ["two"] for r in rows)


def test_fallback_and_limit():
    rows = combine([["1", "2"]] * 5 + [[str(i) for i in range(10)], ["11", "12"]])
    assert rows[0]["tokens"] == ["1"]
    assert len(rows[1]["tokens"]) == 10
