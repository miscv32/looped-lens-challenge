"""Measure complementary evidence against a fixed late readout, without subset search."""
from argparse import ArgumentParser
import asyncio
import json
import numpy as np

from experiments.benchmark.selection import OUT, DEST, WEIGHTS, data, votes


async def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--control", default="jlens-first-pass")
    args = parser.parse_args()
    questions = {uid: q for uid, q in data.read_questions(DEST / "private/questions.jsonl").items()
                 if WEIGHTS.get(q["family"])}
    folder = OUT / args.name
    visits = json.loads((folder / "score.json").read_text())["run"]["visits"]
    lines = await votes(folder, questions, visits)
    controls = [43, 44, 47] if args.control == "jlens-first-pass" else [43, 44, 45, 46, 47]
    references = await votes(OUT / args.control, questions, controls)
    totals = references.sum(0)
    late = totals[:, 0] > totals[:, 1:].max(1)
    family = np.array([q["family"] for q in questions.values()])
    # A line in spelling is judged on its own. There is no plurality rule.
    groups = {"two-hop": np.isin(family, ["chain_intermediates", "arithmetic_intermediates"]),
              "other MC": np.isin(family, ["poetry", "association", "user_modeling"])}
    for label, mask in groups.items():
        print(label, "late correct", late[mask].sum(), "/", mask.sum())
        correct = lines[:, :, 0].any(0)
        print("Misses with any correct new vote", (correct & ~late & mask).sum())
        print("visit correct wrong abstain unique flips_to_pass flips_to_fail")
        for visit, line in zip(visits, lines):
            hit = line[:, 0].astype(bool)
            combined = totals if visit in controls else totals + line
            after = combined[:, 0] > combined[:, 1:].max(1)
            outcomes = [hit, line[:, 1:].any(1), ~line.any(1), hit & ~late,
                        after & ~late, late & ~after]
            print(visit, *(int(x[mask].sum()) for x in outcomes))
    print("spelling hits", dict(zip(visits, lines[:, family == "misspell", 0].sum(1).tolist())))


if __name__ == "__main__":
    asyncio.run(main())
