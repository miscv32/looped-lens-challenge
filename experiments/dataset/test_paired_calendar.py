import asyncio
from collections import Counter
import json
import re

from experiments.dataset.paired_calendar import DAYS, questions
from experiments.dataset.score_eval import score


def test_calendar_pairs():
    rows = list(questions())
    assert len({r["prompt"] for r in rows}) == len(rows) == 100
    assert Counter(r["options"].index(r["intermediate"]) for r in rows) == dict.fromkeys(range(5), 20)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["groups"] == b["groups"]
        assert a["options"] == b["options"]
        assert len(set(a["options"])) == 5
        assert a["intermediate"] != b["intermediate"]
        assert re.sub(r"\d", "#", a["prompt"]) == re.sub(r"\d", "#", b["prompt"])
        for row in (a, b):
            table = dict(re.findall(r"(\w+)=([A-G])", row["prompt"]))
            assert set(table) == set(DAYS) and len(set(table.values())) == 7
            n, direction, start = re.search(r"(\d+) days (before|after) (\w+)", row["prompt"]).groups()
            day = DAYS[(DAYS.index(start) + int(n) * (1 if direction == "after" else -1)) % 7]
            assert row["intermediate"] == day
            assert row["answer"] == table[day]


def test_pair_requires_both(tmp_path):
    rows = list(questions())[:4]
    private = tmp_path / "private"
    private.mkdir()
    (private / "questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    path = tmp_path / "readouts.jsonl"
    with path.open("w") as out:
        for i, row in enumerate(rows):
            token = rows[0 if i == 1 else i]["intermediate"]
            print(json.dumps(dict(id=row["id"], readouts=[dict(layer=43, tokens=[token])])), file=out)
    result = asyncio.run(score(path, dataset=tmp_path, weighted=False))
    assert result["families"]["paired_calendar"]["n"] == 2
    assert result["overall"]["score"] == 0.5
