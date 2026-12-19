"""Build the mixed supervised dataset without running Inkling or fitting a lens."""
import json
import random
from itertools import batched
from collections import Counter
from functools import lru_cache

from transformers import AutoTokenizer

from .arithmetic import generate
from .build_eval import DEST, load, render
from .generate import MODEL, ROOT
from .import_wsb import SOURCE, normalize

DATA = ROOT / "sft"
HELD = {"association", "paired_geography", "poetry", "wrong_intermediate"}


def text_examples():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    for path in sorted((SOURCE / "wsb").glob("*.jsonl")):
        yield from load(path)
    for family in ("arithmetic", "chain"):
        for row in generate(family, 2000, 73, 5):
            yield render(dict(row, family=family))
    path = hf_hub_download("rajpurkar/squad", "plain_text/train-00000-of-00001.parquet",
                           repo_type="dataset", revision="7b6d24c440a36b6815f21b70d25016731768db1f")
    rows = pq.read_table(path, columns=["question", "answers", "context"]).to_pylist()
    random.Random(42).shuffle(rows)
    for row in rows:
        answer = row["answers"]["text"][0].strip()
        if answer.isalpha() and len(answer) > 2 and len(row["context"]) < 800:
            prompt = f"{row['context']}\n{row['question']} Answer in one word."
            yield render(dict(family="squad", prompt=prompt, intermediate=answer))


def image_ids(name):
    from experiments.patch.probe import BATCH, split_images

    ids, _ = split_images(name != "sft-large")
    if name == "sft-medium":
        extra = sorted(set(range(0, 1536, BATCH)) - set(ids))
        for start in random.Random(42).sample(extra, 16):
            ids.extend(range(start, start + BATCH))
    return sorted(ids)


def medium_text(rows):
    # Keep whole 32-prompt batches so sft-large can reuse the NDIF cache.
    batches = list(batched(rows, 32))
    selected = []
    seen = set()
    for family, count in (("wsb", 21), ("arithmetic", 4), ("chain", 7), ("squad", 16)):
        def group(batch):
            key = batch[0]["family"]
            return key if key in ("chain", "arithmetic", "squad") else "wsb"
        pool = [b for b in batches if group(b) == family]
        for _ in range(count):
            batch = max(pool, key=lambda b: len({q["targets"][0] for q in b} - seen))
            pool.remove(batch)
            seen.update(q["targets"][0] for q in batch)
            selected.extend(batch)
    return selected


def quick_text(rows):
    # Pick intact medium batches to reuse the exact same activation cache keys.
    pool = list(batched(rows, 32))
    selected = []
    for family in ("arithmetic_intermediates", "chain_intermediates", "multihop_st",
                   "multilingual_st", "user_modeling", "model_multihop", "arithmetic", "chain"):
        batch = max(pool, key=lambda b: sum(q["family"] == family for q in b))
        pool.remove(batch)
        selected.extend(batch)
    return selected


def build_medium():
    source = DATA / "sft-large"
    if not (source / "images.jsonl").exists():
        build(False)
    ids = set(image_ids("sft-medium"))
    rows = medium_text(load(source / "text.jsonl"))
    images = [r for r in load(source / "images.jsonl") if r["image"] in ids]
    write("sft-medium", rows, images)
    pilot = set(image_ids("sft-quick"))
    write("sft-quick", quick_text(rows), [r for r in images if r["image"] in pilot])


def build(pilot):
    from experiments.patch.probe import DATA as PATCH, split_images
    from experiments.benchmark.practice import DATASET

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

    @lru_cache(None)
    def token(word):
        for prefix in (" ", ""):
            ids = tokenizer.encode(prefix + word, add_special_tokens=False)
            if len(ids) == 1 and tokenizer.decode(ids).strip() == word:
                return ids[0]

    evaluation = load(DEST / "private/questions.jsonl")
    practice = load(DATASET / "private/questions.jsonl")
    seen = {normalize(q["prompt"]) for q in practice}
    if not pilot:
        seen.update(normalize(q["prompt"]) for q in evaluation)
    rows = []
    for q in evaluation if pilot else text_examples():
        if q["family"] in HELD or (pilot and q["groups"]["target_split"] != "dev"):
            continue
        prompt = normalize(q["prompt"])
        target = token(q["intermediate"].strip())
        if prompt in seen or target is None:
            continue
        seen.add(prompt)
        rows.append(dict(family=q["family"], targets=[target], model_input=q["model_input"],
                         cached_id=q["id"] if pilot else None))
        if len(rows) == 8192:
            break
    ids, splits = split_images(pilot)
    labels = json.loads((PATCH / "labels.json").read_text())
    images = []
    for split, indices in zip(("train", "validation", "test"), splits):
        for index in indices.tolist():
            image, patch = divmod(index, 16)
            objects, colours, attrs = labels[ids[image]][1][patch]
            words = [next((w for w in aliases if w.isalpha() and token(w) is not None), "")
                     for aliases in objects]
            targets = sorted({token(w) for w in words + colours + attrs if w and token(w) is not None})
            if targets:
                images.append(dict(image=ids[image], patch=patch, split=split, targets=targets))
    write("sft" if pilot else "sft-large", rows, images)


def write(preset, rows, images):
    folder = DATA / preset
    folder.mkdir(parents=True, exist_ok=True)
    for name, items in (("text", rows), ("images", images)):
        with (folder / f"{name}.jsonl").open("w") as file:
            for item in items:
                print(json.dumps(item, ensure_ascii=False), file=file)
        print(folder.name, name, len(items), Counter(r.get("split", r.get("family")) for r in items))


if __name__ == "__main__":
    for pilot in (True, False):
        build(pilot)
    build_medium()
