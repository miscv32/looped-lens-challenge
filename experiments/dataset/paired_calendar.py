"""Generate a standalone paired calendar benchmark or score its runner output."""
import argparse
import asyncio
import json
from pathlib import Path
from random import Random

from transformers import AutoTokenizer

from .build_eval import render
from .generate import MODEL, ROOT

FAMILY = "paired_calendar"
DEST = ROOT / FAMILY
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def questions(seed=42):
    rng = Random(seed)
    # Each ordered pair of different menu positions occurs at least twice.
    slots = [(i, (i + d) % 5) for i in range(5) for d in (1, 2, 3, 4, 1, 3)]
    slots += [(i, (i + d) % 5) for i in range(5) for d in range(1, 5)]
    rng.shuffle(slots)
    targets = [i % 7 for i in range(50)]
    rng.shuffle(targets)
    for i, (first, positions) in enumerate(zip(targets, slots, strict=True)):
        step = 1 if i % 2 == 0 else -1
        direction = "after" if step == 1 else "before"
        offset = rng.randint(2, 5)
        start = DAYS[(first - step * offset) % 7]
        gold = [DAYS[first], DAYS[(first + step) % 7]]
        codes = dict(zip(DAYS, rng.sample(list("ABCDEFG"), 7)))
        table = ", ".join(f"{day}={codes[day]}" for day in rng.sample(DAYS, 7))
        options = rng.sample([d for d in DAYS if d not in gold], 3)
        for slot, day in sorted(zip(positions, gold)):
            options.insert(slot, day)
        for j, day in enumerate(gold):
            prompt = (f"The daily access codes are {table}. "
                      f"What is the access code {offset + j} days {direction} {start}? "
                      "Reply with just the letter.")
            yield render(dict(id=f"calendar-{i:02}-{j}", family=FAMILY, prompt=prompt,
                              intermediate=day, answer=codes[day], options=options,
                              groups=dict(sample=f"calendar-{i:02}", direction=direction)))


def build():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    for day in DAYS:
        if not any(len(tokenizer.encode(p + day, add_special_tokens=False)) == 1
                   for p in ("", " ")):
            raise ValueError(f"No single token for {day}")
    rows = list(questions())
    for row in rows:
        ids = tokenizer.encode(row["model_input"], add_special_tokens=False)
        row.update(read_position=len(ids) - 1, read_token=tokenizer.decode(ids[-1:]))
    for split in ("private", "public"):
        path = DEST / split / "questions.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as out:
            for row in rows:
                if split == "public":
                    row = {k: row[k] for k in ("id", "model_input", "read_position", "read_token")}
                print(json.dumps(row), file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.score:
        from .score_eval import score
        print(json.dumps(asyncio.run(score(args.score, dataset=DEST, weighted=False)), indent=2))
    else:
        build()
