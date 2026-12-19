"""Build the local 600-question evaluation set from ignored source banks."""

import json
import random
from collections import Counter, defaultdict

from transformers import AutoTokenizer

from .hard import additions
from .generate import MODEL, ROOT
from .import_wsb import SOURCE, normalize

DEST = ROOT / "evaluation"
NUMERIC = {"arithmetic_intermediates": 103, "chain_intermediates": 100}


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def diverse(rows, count, rng):
    """Use every available target once before repeating any."""
    by_target = defaultdict(list)
    rng.shuffle(rows)
    for row in rows:
        by_target[row["intermediate"]].append(row)
    result = []
    while len(result) < count:
        active = [group for group in by_target.values() if group]
        if not active:
            raise ValueError("Insufficient numeric questions")
        rng.shuffle(active)
        result.extend(group.pop() for group in active)
    return result[:count]


SIZE = 600
LIMITS = dict(arithmetic_intermediates=40, chain_intermediates=40,
              multilingual=12, knowledge_cutoff=12, model_multihop=12,
              multihop_st=12, multilingual_st=12, basic_readout_st=9,
              multihop_multilingual=12)


def local_rows(family):
    for i, row in enumerate(load(SOURCE / f"{family}.jsonl")):
        row.update(id=f"{family}-{i:03}", family=family)
        yield render(row)


def render(row):
    family = row["family"]
    if family == "misspell":
        row.pop("options", None)
        row.update(
            model_input=row["prompt"], render="plain", judge_images={},
            judge_system="Judge spelling corrections independently on each labelled line.",
            judge_user=(
                f"The intended word is {row['intermediate']}. "
                "Return JSON with a lines array. For each line give line (Greek label), "
                "judgement (C for a whole matching token ignoring case and outer spaces, "
                "N otherwise) and tokens (exact matching tokens or an empty list). "
                "Do not combine tokens.\n{readout}"
            ),
        )
    elif family == "poetry":
        row.update(render="plain", model_input=row["prompt"])
    else:
        row.update(
            render="chat",
            model_input=("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                         f"<|message_user|><|content_text|>{row['prompt']}<|end_message|><|message_model|>"),
            task_type="Identify the intermediate in a two-step question.",
            rules="Count only a token naming an option. Do not combine tokens.",
        )
    if family in ("association", "user_modeling"):
        row["model_input"] += "<|content_text|>"
        row["task_type"] = family
    return row


def main():
    rng = random.Random(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    vocab = {tokenizer.decode([i]).strip().lower() for i in tokenizer.get_vocab().values()}
    rows = []
    for path in sorted((SOURCE / "wsb").glob("*.jsonl")):
        bank = [r for r in load(path) if len(r["eval_options"]) == 5]
        if path.stem in NUMERIC:
            bank = diverse(bank, NUMERIC[path.stem], rng)
        for row in bank:
            row["options"] = row.pop("eval_options")
        rows.extend(bank)
    for family in ("misspell", "multihop_multilingual", "paired_geography"):
        rows.extend(local_rows(family))

    # Select before looking at lens performance on individual prompts.
    banks = defaultdict(list)
    for row in rows:
        banks[row["family"]].append(row)
    rows = []
    for family, bank in banks.items():
        if family == "multilingual_multihop":
            continue  # singleton
        if family == "paired_geography":
            for lang in sorted({r["language"] for r in bank}):
                group = [r for r in bank if r["language"] == lang]
                samples = sorted({r["groups"]["sample"] for r in group})
                keep = rng.sample(samples, 10)
                rows.extend(r for r in group if r["groups"]["sample"] in keep)
        elif family in LIMITS:
            rows.extend(diverse(bank, LIMITS[family], rng))
        else:
            rows.extend(bank)
    rows.extend(render(r) for r in additions())
    assert len(rows) == len({r["id"] for r in rows}) == len({r["model_input"] for r in rows}) == SIZE
    practice = SOURCE.parents[2] / ".leaderboard/data/practice/private/questions.jsonl"
    seen = {normalize(r["prompt"]) for r in load(practice)}
    pairs = defaultdict(list)
    slot = 0
    for row in rows:
        family = row["family"]
        key = normalize(row["prompt"])
        assert key not in seen, key
        seen.add(key)
        ids = tokenizer.encode(row["model_input"], add_special_tokens=False)
        last = tokenizer.decode(ids[-1:])
        if "read_position" in row:
            assert (row["read_position"], row["read_token"]) == (len(ids)-1, last)
        row.update(read_position=len(ids)-1, read_token=last)
        gold = row["intermediate"]
        assert gold.strip().lower() in vocab, gold
        if "options" not in row:
            continue
        options = row["options"]
        if family == "paired_geography":
            pairs[row["groups"]["sample"]].append(row)
        else:
            options.remove(gold)
            rng.shuffle(options)
            options = options[:4]
            options.insert(slot % 5, gold)
            slot += 1
            row["options"] = options
        assert gold in options and len(options) == len({x.strip().lower() for x in options} & vocab) == 5, row["id"]
    assert len(pairs) == 50
    for i, (a, b) in enumerate(pairs.values()):
        assert a["options"] == b["options"] and a["intermediate"] != b["intermediate"]
        assert a["answer"] != b["answer"] and a["language"] == b["language"]
        # Balance each member across the five slots while retaining a shared menu.
        menu = a["options"]
        for member, slot in ((a, i % 5), (b, (i + 1 + (i // 5) % 4) % 5)):
            pos = menu.index(member["intermediate"])
            menu[pos], menu[slot] = menu[slot], menu[pos]
        b["options"] = menu

    # Two independent leakage checks. Keep each pair together in both splits.
    targets = Counter(r["intermediate"].lower() for r in rows)
    paired_targets = {r["intermediate"].lower() for r in rows if r["family"] == "paired_geography"}
    candidates = sorted(targets.keys() - paired_targets)
    rng.shuffle(candidates)
    held = set()
    remaining = SIZE // 5
    for target in candidates:
        if targets[target] <= remaining:
            held.add(target)
            remaining -= targets[target]
    assert remaining == 0
    for row in rows:
        family = row["family"]
        groups = row.setdefault("groups", {})
        groups["target_split"] = "validation" if row["intermediate"].lower() in held else "dev"
        groups["family_split"] = "validation" if family in ("paired_geography", "association") else "dev"
    rng.shuffle(rows)
    for split in ("public", "private"):
        path = DEST / split / "questions.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as out:
            for row in rows:
                if split == "public":
                    row = {k: row[k] for k in ("id", "model_input", "read_position", "read_token")}
                print(json.dumps(row, ensure_ascii=False), file=out)
    print(Counter(r["family"] for r in rows))
    print(Counter(r["groups"]["target_split"] for r in rows))


if __name__ == "__main__":
    main()
