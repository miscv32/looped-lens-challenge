"""Score runner readouts offline, including paired and option-free items."""

import asyncio
import json
import math
import sys
from pathlib import Path

from .build_eval import DEST

sys.path.insert(0, str(DEST.parents[3] / "final-evals"))
from lens_eval import data, judge, prompts, scoring


# Hypothesized dataset proxies, in percentage points. Keep diagnostics visible.
E_SCORE = 0.02
E_WEIGHT = 0.20
WEIGHTS = {
    "misspell": 20,
    "arithmetic_intermediates": 20,
    "user_modeling": 20 / 3, "poetry": 20 / 3, "association": 20 / 3,
    "chain_intermediates": 20,
    "wrong_intermediate": 0, "knowledge_cutoff": 0, "multilingual": 0,
    "multihop_multilingual": 0, "model_multihop": 0, "multilingual_st": 0,
    "multihop_st": 0, "basic_readout_st": 0,
}


def weighted_card(card):
    families = card["families"]
    if families.keys() != WEIGHTS.keys() or not math.isclose(sum(WEIGHTS.values()) / 100 + E_WEIGHT, 1):
        raise ValueError("Check evaluation families and weights")
    for name, result in families.items():
        result["weight"] = WEIGHTS[name] / 100
    card["overall"]["fixed_e"] = dict(score=E_SCORE, weight=E_WEIGHT)
    card["overall"]["score"] = round(E_SCORE * E_WEIGHT + sum(
        result["weight"] * result["score"] for result in families.values()
    ), 4)
    return card


async def score(path, *, dataset=DEST, weighted=True):
    questions = data.read_questions(dataset / "private/questions.jsonl")
    skipped = {uid for uid, q in questions.items() if weighted and q["family"] == "paired_geography"}
    for uid in skipped:
        del questions[uid]
    submissions = {}
    with path.open() as file:
        for line in file:
            obj = json.loads(line)
            if obj["id"] in skipped:
                continue  # Legacy 600-row readouts.
            sub, error = data.clean_submission(obj, questions)
            if error or sub["id"] in submissions:
                raise ValueError(error or f"Duplicate ID {sub['id']}")
            submissions[sub["id"]] = sub["readouts"]

    exact = judge.StringMatchJudge()
    results = []
    for uid, q in questions.items():
        row = dict(id=uid, family=q["family"], status="missing")
        results.append(row)
        if uid not in submissions:
            row["pass"] = False
            continue
        lines = submissions[uid]
        if "options" in q:
            parsed = (await exact.map(*prompts.build(q, lines)))["parsed"]
        else:
            # The stock exact judge only parses multiple-choice prompts.
            gold = q["intermediate"].strip().lower()
            parsed = {"lines": []}
            for label, line in zip(prompts.LINE_LABELS, lines):
                hits = [t for t in line["tokens"] if t.strip().lower() == gold]
                parsed["lines"].append(dict(line=label, judgement="C" if hits else "N", tokens=hits))
        row.update(scoring.score_question(q, lines, parsed), status="judged")
    card = scoring.score_card(results, questions, {"judge_model": "local-exact"})
    return weighted_card(card) if weighted else card


if __name__ == "__main__":
    print(json.dumps(asyncio.run(score(Path(sys.argv[1]))), indent=2))
