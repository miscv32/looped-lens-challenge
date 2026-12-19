"""Diagnostic checks on held-out targets, paired cities and word forms."""
import argparse
from collections import defaultdict
import json
import unicodedata

from experiments.benchmark.selection import OUT, DEST, WEIGHTS, data, scoring

# Evaluation only. Apply equally to all five choices, never to model rankings.
ADJECTIVES = dict(zip(
    "Argentina Australia Austria Belgium Brazil Canada Chile China Denmark Egypt Finland France Germany Greece India Ireland Italy Japan Mexico Netherlands Norway Pakistan Peru Poland Portugal Russia Spain Sweden Thailand Turkey".lower().split(),
    "Argentine Australian Austrian Belgian Brazilian Canadian Chilean Chinese Danish Egyptian Finnish French German Greek Indian Irish Italian Japanese Mexican Dutch Norwegian Pakistani Peruvian Polish Portuguese Russian Spanish Swedish Thai Turkish".lower().split(),
    strict=True))


def forms(word):
    word = word.lower().strip()
    yield word
    if not word.isalpha():
        return
    yield ''.join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))
    if word in ADJECTIVES:
        yield ADJECTIVES[word]
        return
    if len(word) >= 4:
        yield word + "s"
        yield word + "ed"
        yield word.removesuffix("e") + "ing"
        if word.endswith("y"):
            yield word[:-1] + "ies"


def paired(name):
    import nnsight
    import torch
    from transformers import AutoTokenizer
    from experiments.activations.loader import Activations
    from experiments.benchmark.tuned import load_training, translate, distinct_tokens
    from experiments.benchmark.token_bias import token_bias
    from experiments.tuned.run import OUT as TRAINING
    from runner.lens import token_strings

    cache = Activations()
    report, weights, _ = load_training(TRAINING / name)
    visits = report["args"]["visits"]
    ids = [k for k in cache.rows if k.startswith("paired_geography-")]
    assert len(ids) == 100
    states = translate(cache.h[[cache.rows[k] for k in ids]], visits, weights)
    repo = cache.metadata["model"]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=cache.metadata["revision"])
    model = nnsight.TransformersModel(repo, task="image-text-to-text")
    bias = token_bias(tokenizer, model.config.text_config.unpadded_vocab_size)
    rows = [[], []]
    step = 100 // len(visits)
    for start in range(0, len(ids), step):
        x = states[start:start+step].clone()
        with model.session(remote=True):
            with torch.no_grad():
                norm = model.model.language_model.norm
                logits = model.logit_softcap(model.lm_head(norm(x.flatten(0, 1).to(norm.device))).float())
                plain = logits.topk(30).indices
                logits.add_(bias.to(logits.device))
                top = nnsight.save(torch.stack([plain, logits.topk(30).indices]).cpu())
        for output, values in zip(rows, top, strict=True):
            for uid, result in zip(ids[start:start+step], values.reshape(-1, len(visits), 30), strict=True):
                lines = [dict(layer=v, tokens=distinct_tokens(token_strings(tokenizer, t.tolist())))
                         for v, t in zip(visits, result, strict=True)]
                output.append(json.dumps(dict(id=uid, readouts=lines), ensure_ascii=False))
    for suffix, output in zip(["", "-token-bias"], rows):
        folder = OUT / (name + suffix)
        folder.mkdir(exist_ok=True)
        (folder / "pairs.jsonl").write_text("\n".join(output) + "\n")


def assess(rows, questions, visits, relaxed):
    families = defaultdict(lambda: defaultdict(list))
    for uid, q in questions.items():
        family = q["family"]
        if family != "paired_geography" and not WEIGHTS.get(family):
            continue
        lines = [rows[uid][v] for v in visits]
        if "options" in q:
            choices = defaultdict(set)
            for option in q["options"]:
                for key in (forms(option) if relaxed else [option.lower().strip()]):
                    choices[key].add(option)
            votes = {}
            for v, tokens in zip(visits, lines):
                for token in tokens:
                    matches = choices.get(token.strip().lower())
                    if matches:
                        if len(matches) == 1:
                            votes[v] = next(iter(matches))
                        break
            score = scoring.plurality(votes, q["intermediate"])
        else:
            score = sum(q["intermediate"].strip().lower() in [t.strip().lower() for t in line]
                        for line in lines) / len(lines)
        groups = data.groups_of(q)
        families[family][groups.get("sample", uid)].append(score)
        if family != "paired_geography":
            families[groups["target_split"] + "/" + family][uid].append(score)
    scores = {f: sum(min(x) for x in units.values()) / len(units) for f, units in families.items()}
    for split in ("dev", "validation"):
        scores[split] = sum(w * scores[split + "/" + f] for f, w in WEIGHTS.items() if w) / 80
    return {f: round(x, 4) for f, x in scores.items() if "/" not in f}


def report(names, sets):
    questions = data.read_questions(DEST / "private/questions.jsonl")
    for suffix in ("", "-token-bias"):
        rows = defaultdict(dict)
        for name in names:
            for file in ("readouts.jsonl", "pairs.jsonl"):
                for line in (OUT / (name + suffix) / file).read_text().splitlines():
                    obj = json.loads(line)
                    rows[obj["id"]].update({r["layer"]: r["tokens"] for r in obj["readouts"]})
        for visits in sets:
            print(suffix or "plain", visits)
            for relaxed in (False, True):
                print("forms" if relaxed else "exact", assess(rows, questions, visits, relaxed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs")
    parser.add_argument("--diverse", action="store_true")
    args = parser.parse_args()
    if args.pairs:
        paired(args.pairs)
    else:
        names = ["jlens-v3-scale-400"]
        sets = [[44], [43, 44], [43, 44, 45, 46, 47]]
        if args.diverse:
            names.append("jlens-diverse-100")
            sets.extend([[17, 29, 41, 44], [30, 36, 42, 44], [40, 41, 42, 43, 44]])
        report(names, sets)
