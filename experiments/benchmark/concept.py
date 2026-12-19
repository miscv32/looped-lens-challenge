"""Evaluate the concept rankers with target-grouped out-of-fold predictions."""
import asyncio
import json
import time

import torch
from safetensors.torch import load_file

from experiments.benchmark.dashboard import build
from experiments.benchmark.practice import DATASET
from experiments.benchmark.run import OUT, TRAINING, report, save_card
from experiments.benchmark.selection import votes
from experiments.benchmark.validate import validate
from experiments.dataset.score_eval import DEST, data, score
from experiments.tuned.concept import (FOLDS, ROUTER, VISITS, add_background, features,
                                       model, prepare, questions)
from runner.lens import token_strings
from submission import lenses


def independent(folder, trained):
    """Compare proxy C on questions excluded from the original J++ weight fit."""
    qs = {uid: q for uid, q in data.read_questions(DEST / "private/questions.jsonl").items()
          if uid not in trained and q["family"] in {"association", "poetry", "user_modeling"}}
    def passed(path):
        counts = asyncio.run(votes(path, qs, VISITS)).sum(0)
        return counts[:, 0] > counts[:, 1:].max(1)
    before, after = passed(OUT / "patch-zero"), passed(folder)
    return dict(n=len(qs), before=int(before.sum()), after=int(after.sum()),
                gained=int((after & ~before).sum()), lost=int((before & ~after).sum()))


@torch.no_grad()
def run(name):
    start = time.monotonic()
    source = TRAINING / name
    if not (source / "fit.json").exists():
        raise SystemExit(f"Run ./train {name} first")
    settings = json.loads((source / "fit.json").read_text())
    tokenizer, c, ids, practice, meta, training, digest, groups, vocab, semantic = prepare()
    if settings["base_sha256"] != digest or settings["dataset_sha256"] != meta["dataset_sha256"]:
        raise ValueError("Changed training data")
    _, folds = questions(ids)
    folds = torch.cat((folds, torch.full((len(practice),), FOLDS)))
    x = features(name, c, vocab)
    scores = torch.empty_like(c["values"])
    for fold in range(FOLDS + 1):
        params = load_file(source / f"{fold}.safetensors")
        mask = folds == fold
        z = x[mask]
        if "background" in params:
            z = add_background(z, c["indices"][mask].long(), params.pop("background"))
        z = ((z - params.pop("mean")) / params.pop("std")).clamp(-6, 6)
        net = model(z.size(-1))
        net.load_state_dict(params)
        scores[mask] = net(z).squeeze(-1)
    ranked = c["indices"].gather(-1, scores.argsort(descending=True, stable=True))
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    for filename, keys, offset in (("readouts", ids, 0), ("practice", practice, len(ids))):
        path = folder / f"{filename}.jsonl"
        with path.open("w") as out:
            for i, uid in enumerate(keys, offset):
                rows = c["ids"][i].tolist()
                lines = []
                for j, visit in enumerate(VISITS):
                    raw, boosted = rows[5:] if visit == 44 else ([], [])
                    candidates = ranked if semantic[i] else c["indices"]
                    pred = lenses._rank(rows[j], candidates[i, j].tolist(), raw, boosted, groups)
                    lines.append(dict(layer=visit, tokens=token_strings(tokenizer, pred)))
                print(json.dumps(dict(id=uid, readouts=lines), ensure_ascii=False), file=out)
        validate(path, keys, VISITS)
    card = asyncio.run(score(folder / "readouts.jsonl"))
    card["practice"] = asyncio.run(score(folder / "practice.jsonl", dataset=DATASET, weighted=False))["overall"]
    fitted = set(training["benchmark_ids"])
    card["concept_holdout"] = independent(folder, fitted)
    card["run"].update(experiment=name, lens="concept ranker", router=ROUTER, visits=VISITS,
                       base="patch-zero text", weights_sha256=digest, target_folds=FOLDS,
                       dataset_sha256=meta["dataset_sha256"], seconds=round(time.monotonic()-start, 2),
                       training_overlap=len(fitted.intersection(ids)))
    save_card(folder / "score.json", card)
    report(card)
    print("Association, poetry and user modeling excluding J++ fit", card["concept_holdout"])
    build(OUT)
