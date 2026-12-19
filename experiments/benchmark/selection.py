"""Search fixed visit sets using cached exact votes and stratified validation."""
import argparse
import asyncio
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from experiments.dataset.score_eval import DEST, WEIGHTS, E_SCORE, E_WEIGHT, data, judge, prompts, scoring

OUT = Path(__file__).parent / "output"
LATE = list(range(43, 48))
EARLY = [17, 23, 29, 30, 33, 36, 38, 40, 41, 42]


async def votes(folder, questions, visits, *, filename="readouts.jsonl"):
    exact = judge.StringMatchJudge()
    result = np.zeros((len(visits), len(questions), 5), dtype=np.int8)
    indices = {uid: i for i, uid in enumerate(questions)}
    seen = set()
    with (folder / filename).open() as f:
        for line in f:
            obj = json.loads(line)
            uid = obj["id"]
            if uid not in questions:
                continue
            assert uid not in seen
            seen.add(uid)
            i, q = indices[uid], questions[uid]
            sub, error = data.clean_submission(obj, questions)
            if error:
                raise ValueError(error)
            rows = {r["layer"]: r for r in sub["readouts"]}
            lines = [rows[v] for v in visits]
            if "options" in q:
                parsed = (await exact.map(*prompts.build(q, lines)))["parsed"]
                named, _ = scoring.verified_mapping(parsed, lines, 5)
                gold = q["options"].index(q["intermediate"])
                for v, option in scoring.layer_votes(named).items():
                    result[visits.index(v), i, (option-gold) % 5] = 1
            else:
                gold = q["intermediate"].strip().lower()
                for j, row in enumerate(lines):
                    result[j, i, 0] = any(t.strip().lower() == gold and scoring._norm(t)
                                          for t in row["tokens"])
    if seen != questions.keys():
        raise ValueError(f"Incomplete readouts in {folder}")
    return result


def search(pool, questions):
    visits = sorted(pool)
    candidates = [c for n in range(1, min(10, len(visits))+1) for c in combinations(visits, n)]
    families = np.array([q["family"] for q in questions.values()])
    share = np.array(["options" not in q for q in questions.values()])
    rng = np.random.default_rng(0)
    folds = np.empty(len(questions), dtype=int)
    groups = []
    for family, weight in WEIGHTS.items():
        if weight:
            indices = rng.permutation(np.flatnonzero(families == family))
            folds[indices] = np.arange(len(indices)) % 5
            groups.append((indices, weight / 100))

    def weighted(values, exclude=None):
        scores = E_WEIGHT * E_SCORE
        for idx, weight in groups:
            if exclude is not None:
                idx = idx[folds[idx] != exclude]
            scores += weight * np.round(values[:, idx].mean(1), 4)
        return np.round(scores, 4)

    # Keep only the best development candidate per fold and its held-out predictions.
    best = np.full(5, -1.)
    chosen = [None] * 5
    held = np.empty(len(questions))
    scores = {}
    flat = np.stack([pool[v] for v in visits]).reshape(len(visits), -1)
    for start in range(0, len(candidates), 256):
        batch = candidates[start:start+256]
        masks = np.array([[v in c for v in visits] for c in batch], dtype=np.int8)
        counts = (masks @ flat).reshape(len(batch), -1, 5)
        correct = counts[:, :, 0]
        values = (correct > counts[:, :, 1:].max(2)).astype(float)
        values[:, share] = np.round(correct[:, share] / masks.sum(1)[:, None], 4)
        scores.update(zip(batch, weighted(values)))
        for fold in range(5):
            dev = weighted(values, fold)
            i = dev.argmax()
            if dev[i] > best[fold]:
                best[fold], chosen[fold] = dev[i], batch[i]
                held[folds == fold] = values[i, folds == fold]
    ranked = sorted(scores, key=scores.get, reverse=True)
    diverse = []
    for c in ranked:
        if all(len(set(c)^set(other)) >= 4 for other in diverse):
            diverse.append(c)
            if len(diverse) == 6:
                break
    return dict(tested=len(scores), late=scores[tuple(LATE)], cv=weighted(held[None])[0],
                folds=chosen, diverse=[(c, scores[c]) for c in diverse],
                sizes=[next((c, scores[c]) for c in ranked if len(c) == n)
                       for n in range(1, min(10, len(visits))+1)])


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--late", choices=[100, 400], type=int, default=400)
    parser.add_argument("--bias", action="store_true")
    args = parser.parse_args()
    questions = {uid: q for uid, q in data.read_questions(DEST / "private/questions.jsonl").items()
                 if WEIGHTS.get(q["family"])}
    assert all(len(q.get("options", range(5))) == 5 and "sample" not in data.groups_of(q)
               for q in questions.values())
    suffix = "-token-bias" if args.bias else ""
    late = f"jlens-v3-scale-{args.late}{suffix}"
    sources = ({'jlens-v4': [41, 42], 'jlens-v5': [32, 36, 40], 'jlens-v6': [17, 29]}
               if args.cached else {"jlens-diverse-100" + suffix: EARLY})
    sources[late] = LATE
    pool = {}
    for name, visits in sources.items():
        pool.update(zip(visits, await votes(OUT / name, questions, visits), strict=True))
    result = search(pool, questions)
    expected = json.loads((OUT / late / "score.json").read_text())["overall"]["score"]
    if result["late"] != expected:
        raise ValueError((result["late"], expected))
    print(json.dumps(dict(sources=sources, **result)))


if __name__ == "__main__":
    asyncio.run(main())
