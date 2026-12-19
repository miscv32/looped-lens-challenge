"""Cache Franken projections once and sweep language reranking locally."""
import asyncio
import hashlib
import json
import time
from contextlib import redirect_stdout, redirect_stderr

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from experiments.activations.loader import Activations
from experiments.benchmark import adaptive, franken
from experiments.benchmark.practice import DATASET, practice_states
from experiments.benchmark.run import OUT, TRAINING, save_card
from experiments.benchmark.tuned import distinct_tokens, load_training, translate
from experiments.benchmark.validate import benchmark_rows, check_inputs, validate
from experiments.dataset.score_eval import score
from experiments.language.probe import DATA, VISITS, predict, records

CACHE = OUT / ".language"
K = 1024


def projections(model, tokenizer, hidden, weights, digest):
    states = translate(hidden, VISITS, weights)
    codes = franken.vocabulary(tokenizer, model.config.text_config.unpadded_vocab_size)
    batches = []
    for i in range(0, len(hidden), 20):
        x, raw = states[i:i+20].clone(), hidden[i:i+20, 44].clone()
        key = hashlib.sha256(f"{digest}-{K}".encode())
        for t in (x, raw, codes):
            key.update(t.view(torch.uint8).numpy().tobytes())
        path = CACHE / (key.hexdigest() + ".safetensors")
        if not path.exists():
            with (CACHE / "ndif.log").open("a") as log, redirect_stdout(log), redirect_stderr(log):
                for attempt in range(3):
                    try:
                        ids, indices, values = franken.decode(model, x, raw, codes, candidates=K)
                        break
                    except Exception as error:
                        if attempt == 2 or "timed out" not in str(error).lower():
                            raise
                        time.sleep(2 ** attempt)
            tmp = path.with_suffix(".tmp")
            save_file(dict(ids=ids, indices=indices, values=values), tmp)
            tmp.replace(path)
        batches.append(load_file(path))
        print(f"Candidates {i+len(x)}/{len(hidden)}")
    return {k: torch.cat([b[k] for b in batches]) for k in batches[0]}


def inputs():
    import nnsight
    torch.set_num_threads(4)
    CACHE.mkdir(exist_ok=True, parents=True)
    data, weights, digest = load_training(TRAINING / adaptive.BASE)
    cache = Activations()
    meta = cache.metadata
    ids = check_inputs()
    idx = benchmark_rows(ids)
    tokenizer = AutoTokenizer.from_pretrained(meta["model"], revision=meta["revision"], local_files_only=True)
    model = nnsight.TransformersModel(meta["model"], task="image-text-to-text")
    practice, ph = practice_states(model, meta)
    hidden = torch.cat([cache.h[idx], ph])
    candidates = projections(model, tokenizer, hidden, weights, digest)
    return tokenizer, hidden, candidates, [ids[i] for i in idx], practice, meta, data, digest


def affinity(tokenizer, languages):
    """Estimate token specificity from MASSIVE train, pooling case and whitespace variants."""
    import numpy as np
    from collections import Counter
    from itertools import batched
    key = hashlib.sha256(json.dumps([languages, tokenizer.get_vocab()], sort_keys=True).encode())
    path = CACHE / f"affinity-{key.hexdigest()}.safetensors"
    if path.exists():
        return load_file(path)["affinity"]
    texts = {lang: set() for lang in languages}
    for row in records():
        if row["partition"] == "train":
            texts[row["locale"].split("-")[0]].add(row["utt"].strip())
    tokens = [tokenizer.decode([i]).strip().casefold() for i in range(len(tokenizer))]
    counts = np.zeros((len(languages), len(tokens)), dtype=np.float32)
    for i, lang in enumerate(languages):
        freq = Counter()
        for batch in batched(sorted(texts[lang]), 512):
            rows = tokenizer(list(batch), add_special_tokens=False)["input_ids"]
            freq.update(tokens[t] for row in rows for t in row)
        counts[i] = [freq[t] if t.isalpha() else 0 for t in tokens]
    # Smooth rare tokens and reward language-specific words over universal ones.
    c = torch.from_numpy(counts)
    relative = c / c.sum(1, keepdim=True).clamp_min(1)
    lift = (relative / relative.mean(0).clamp_min(1e-12)).clamp_min(1)
    result = lift.log() / torch.tensor(float(len(languages))).log() * c / (c + 1)
    save_file({"affinity": result}, path)
    return result


def language_bias(hidden, tokenizer, indices, skip_english):
    from safetensors import safe_open
    path = DATA / (DATA / "current").read_text().strip() / "probe.safetensors"
    with safe_open(path, framework="pt") as f:
        meta = f.metadata()
        if json.loads(meta["visits"]) != VISITS:
            raise ValueError("Incompatible language probe visits")
        languages = json.loads(meta["languages"])
        table = affinity(tokenizer, languages)
    weights = load_file(path)
    logits = torch.stack([predict(hidden[:, v], v, weights) for v in VISITS], 1)
    confidence, lang = logits.softmax(-1).max(-1)
    if skip_english:
        confidence[lang == languages.index("en")] = 0
    return confidence[..., None] * table[lang[..., None], indices.long()], hashlib.sha256(path.read_bytes()).hexdigest()


def rerank(original, candidates):
    # Keep every number and every slot count exactly as Franken selected them.
    words = iter(distinct_tokens(t for t in candidates if not t.strip().isdecimal()))
    return [t if t.strip().isdecimal() else next(words, t) for t in original]


def language_runs(skip_english, c, bias, base, token):
    prefix = "franken-language-nonen" if skip_english else "franken-language"
    for strength in [0, 0.5, 1, 2, 3, 4, 6, 8]:
        adjusted = c["values"] + strength * bias
        order = adjusted.argsort(descending=True, stable=True)[..., :64]
        ranked = c["indices"].gather(-1, order).tolist()

        def decode(i, ranked=ranked, strength=strength):
            if not strength:
                return base[i]
            return [dict(layer=r["layer"], tokens=rerank(r["tokens"], map(token, row)))
                    for r, row in zip(base[i], ranked[i], strict=True)]

        yield f"{prefix}-{strength:g}", strength, decode


def sweep(skip_english=False, coverage=False, no_language=False):
    from functools import lru_cache
    from experiments.benchmark.dashboard import build
    from runner.lens import token_strings
    tokenizer, hidden, c, ids, practice, meta, data, digest = inputs()
    if no_language:
        bias, probe_digest = None, None
    else:
        bias, probe_digest = language_bias(hidden, tokenizer, c["indices"], skip_english)

    @lru_cache(None)
    def token(i):
        return token_strings(tokenizer, [i])[0]

    base = [franken.combine([distinct_tokens(map(token, row)) for row in rows])
            for rows in c["ids"].tolist()]
    if coverage:
        from experiments.benchmark.coverage import variants
        runs = variants(tokenizer, token, c, bias, base)
    else:
        runs = language_runs(skip_english, c, bias, base, token)
    for name, strength, decode in runs:
        start = time.monotonic()
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        for filename, questions, offset in [("readouts", ids, 0), ("practice", practice, len(ids))]:
            path = folder / f"{filename}.jsonl"
            with path.open("w") as out:
                for i, uid in enumerate(questions, offset):
                    lines = decode(i)
                    print(json.dumps(dict(id=uid, readouts=lines), ensure_ascii=False), file=out)
            validate(path, questions, VISITS)
        card = asyncio.run(score(folder / "readouts.jsonl"))
        card["practice"] = asyncio.run(score(folder / "practice.jsonl", dataset=DATASET, weighted=False))["overall"]
        card["run"].update(experiment=folder.name, base=adaptive.BASE, lens="j_lens",
                           decoder="franken-coverage" if coverage else "franken-language", visits=VISITS, candidates=K,
                           strength=strength, skip_english=skip_english, probe_sha256=probe_digest, weights_sha256=digest,
                           training=data["args"], training_overlap=len(set(data["benchmark_ids"]).intersection(ids)),
                           dataset_sha256=meta["dataset_sha256"], seconds=round(time.monotonic()-start, 2))
        save_card(folder / "score.json", card)
        print(folder.name, "overall", card["overall"]["score"], "spelling",
              card["families"]["misspell"]["score"], "practice", card["practice"]["score"])
    build(OUT)


if __name__ == "__main__":
    sweep()
