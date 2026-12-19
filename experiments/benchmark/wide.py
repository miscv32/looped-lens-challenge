"""Matched four-window comparison with the same vocabulary filter."""
import asyncio
import json
import numpy as np

from experiments.benchmark.selection import OUT, DEST, WEIGHTS, data, votes
from experiments.benchmark.tuned import load_training
from experiments.tuned.jpp import save_variant
from experiments.tuned.run import OUT as TRAINING, JLENS_VISITS

CONTROL = "jlens-wide-control"
WIDE = "jpp-wide"


def control():
    weights = {}
    sources = {}
    for name in ("jlens-first-pass", "jlens-diverse-4"):
        report, part, sha = load_training(TRAINING / name)
        assert report["args"]["steps"] == 4 and report["args"]["dim_batch"] == 4
        if sources:
            assert digest == report["tokens_sha256"]
        digest = report["tokens_sha256"]
        sources[name] = sha
        for v in report["args"]["visits"]:
            if v in JLENS_VISITS[WIDE]:
                for suffix in ("weight", "bias"):
                    key = f"{v}.{suffix}"
                    weights[key] = part[key]
    report["args"]["visits"] = [v for v in JLENS_VISITS[WIDE] if f"{v}.weight" in weights]
    report["sources"] = sources
    save_variant(TRAINING / CONTROL, report, weights)


async def compare():
    questions = {uid: q for uid, q in data.read_questions(DEST / "private/questions.jsonl").items()
                 if WEIGHTS.get(q["family"])}
    family = np.array([q["family"] for q in questions.values()])
    spell = family == "misspell"
    math = np.isin(family, ["chain_intermediates", "arithmetic_intermediates"])
    other = ~(spell | math)
    baseline = await votes(OUT / "jlens-v3-scale-400", questions, list(range(43, 48)))
    counts = baseline.sum(0)
    late = counts[:, 0] > counts[:, 1:].max(1)
    for name in (CONTROL, WIDE):
        report = json.loads((TRAINING / name / "run.json").read_text())
        if name == CONTROL:
            digest = report["tokens_sha256"]
        assert digest == report["tokens_sha256"]
        visits = report["args"]["visits"]
        lines = await votes(OUT / name, questions, visits)
        print(name, "visit math other wrong spelling rescued lost")
        for v, line in zip(visits, lines):
            hit = line[:, 0]
            updated = counts + line
            after = updated[:, 0] > updated[:, 1:].max(1)
            print(v, hit[math].sum(), hit[other].sum(), line[:, 1:].sum(), hit[spell].sum(),
                  ((~late & after) & ~spell).sum() if v < 43 else "-",
                  ((late & ~after) & ~spell).sum() if v < 43 else "-")
        for label, mask in (("math", math), ("other", other), ("spelling", spell)):
            print(label, "any hit before coda", lines[np.array(visits) < 42][:, mask, 0].any(0).sum())


if __name__ == "__main__":
    if not (TRAINING / CONTROL).exists():
        control()
    if (OUT / WIDE / "score.json").exists():
        asyncio.run(compare())
