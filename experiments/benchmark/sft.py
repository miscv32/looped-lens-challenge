"""Offline replay of the shared token lens."""
import asyncio
import json
import time

import torch
from transformers import AutoTokenizer

from experiments.activations.loader import Activations
from experiments.benchmark.dashboard import build
from experiments.benchmark.practice import DATASET, practice_states
from experiments.benchmark.run import OUT, report, save_card
from experiments.benchmark.validate import benchmark_rows, check_inputs, validate
from experiments.dataset.score_eval import score
from experiments.dataset.sft import DATA, HELD, MODEL, load
from experiments.tuned.sft import COLUMNS, VISITS, dataset, logits, restore
from runner.lens import token_strings
from experiments.tuned.sft_head import frozen_head


def predict(lens, states, decoder):
    # Stack visits into one batch so each projection reuses the frozen head.
    predictions = []
    for x in states.split(64):
        visits = torch.arange(len(VISITS)).expand(len(x), -1)
        blocks = x[:, None, :4].expand(-1, len(VISITS), -1, -1)
        hidden = lens(blocks, x[:, 4:], visits)
        predictions.append(logits(hidden, *decoder).topk(10).indices)
    return torch.cat(predictions)


def write(path, ids, predictions, tokenizer):
    with path.open("w") as file:
        for uid, lines in zip(ids, predictions.tolist(), strict=True):
            readouts = [dict(layer=v, tokens=token_strings(tokenizer, tokens))
                        for v, tokens in zip(VISITS, lines, strict=True)]
            print(json.dumps(dict(id=uid, readouts=readouts), ensure_ascii=False), file=file)
    validate(path, ids, VISITS)


@torch.no_grad()
def run(name):
    torch.set_num_threads(4)
    start = time.monotonic()
    lens = restore(name)
    norm, head = frozen_head()
    decoder = norm, head.float()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    cache = Activations()
    ids = check_inputs()
    indices = benchmark_rows(ids)
    folder = OUT / name
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "readouts.jsonl"
    write(path, [ids[i] for i in indices], predict(lens, cache.h[indices][:, COLUMNS], decoder), tokenizer)
    card = asyncio.run(score(path))
    practice, h = practice_states(None, cache.metadata)
    path = folder / "practice.jsonl"
    write(path, practice, predict(lens, h[:, COLUMNS], decoder), tokenizer)
    card["practice"] = asyncio.run(score(path, dataset=DATASET, weighted=False))["overall"]

    images, rows = dataset(name, "test")
    predictions = predict(lens, images, decoder)
    hits = sum((p[..., None] == torch.tensor(r["targets"])).any(1).sum().item()
               for p, r in zip(predictions, rows, strict=True))
    total = len(VISITS) * sum(len(r["targets"]) for r in rows)
    card["image_recall"] = dict(score=hits / total, passed=hits, n=total, patches=len(rows))
    held = [card["families"][f] for f in HELD if f in card["families"]]
    passed, count = sum(x["passed"] for x in held), sum(x["n"] for x in held)
    card["held_out"] = dict(score=passed / count, passed=passed, n=count)
    overlap = sum(r["cached_id"] is not None for r in load(DATA / name / "text.jsonl"))
    card["run"].update(experiment=name, lens="shared MLP", visits=VISITS, training_overlap=overlap,
                       dataset_sha256=cache.metadata["dataset_sha256"], seconds=round(time.monotonic()-start, 1))
    save_card(folder / "score.json", card)
    report(card)
    print(f"Held-out text families {passed}/{count} ({passed/count:.2%})")
    print(f"ADE20K mean per-visit micro recall@10 {hits/total:.2%} across {len(rows)} patches")
    baseline = OUT / "logit-lens-late" / "score.json"
    if baseline.exists():
        base = json.loads(baseline.read_text())
        if (base["run"]["dataset_sha256"] == cache.metadata["dataset_sha256"]
                and base["run"]["visits"] == VISITS):
            before = sum(base["families"][f]["passed"] for f in HELD if f in card["families"])
            print(f"Held-out change vs late logit lens {passed-before:+d} questions (baseline {before}/{count})")
    build(OUT)
