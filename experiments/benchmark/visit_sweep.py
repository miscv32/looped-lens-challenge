"""Diagnostic raw logit ranks on cached Franken misses."""
import argparse
import asyncio
import hashlib
import time
import hashlib
from functools import lru_cache

import nnsight
import torch
from transformers import AutoTokenizer

from experiments.activations.loader import Activations
from experiments.benchmark.practice import DATASET, practice_states
from experiments.benchmark.selection import OUT, DEST, LATE, data, votes
from experiments.benchmark.tuned import decode
from runner.lens import token_strings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--practice-only", action="store_true")
    args = parser.parse_args()
    cache = Activations()
    meta = cache.metadata
    model = nnsight.TransformersModel(meta["model"], task="image-text-to-text")
    tok = AutoTokenizer.from_pretrained(meta["model"], revision=meta["revision"], local_files_only=True)
    ids, ph = practice_states(model, meta)
    folder = OUT / "franken-coverage-clean"
    questions = data.read_questions(DEST / "private/questions.jsonl")
    questions = {k: v for k, v in questions.items()
                 if v["family"] in ("arithmetic_intermediates", "chain_intermediates")}
    counts = asyncio.run(votes(folder, questions, LATE)).sum(0)
    misses = [(q, cache.h[cache.rows[k]]) for (k, q), a in zip(questions.items(), counts)
              if a[0] <= max(a[1:])]
    if args.practice_only:
        misses = []
    practice = data.read_questions(DATASET / "private/questions.jsonl")
    counts = asyncio.run(votes(folder, practice, LATE, filename="practice.jsonl")).sum(0)
    misses.extend((q, ph[ids.index(k)]) for (k, q), a in zip(practice.items(), counts)
                  if a[0] <= max(a[1:]))

    @lru_cache(None)
    def text(i):
        return token_strings(tok, [i])[0].strip().lower()

    output = OUT / ".visit-sweep"
    output.mkdir(exist_ok=True)
    print(len(misses), "misses")
    from nnsight.intervention.backends import remote
    # nnsight passes this default to httpx for connect/write, overriding read separately.
    remote._CONNECT_TIMEOUT = None
    for start in range(0, len(misses), 1):
        batch = misses[start:start+1]
        paths = [output / (hashlib.sha256(h.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()+".pt")
                 for _, h in batch]
        missing = [i for i, path in enumerate(paths) if not path.exists()]
        if missing:
            states = torch.stack([batch[i][1] for i in missing])
            for attempt in range(3):
                try:
                    result = decode(model, states, k=1024, softcap=False)
                    break
                except Exception as exc:
                    if attempt == 2 or "timed out" not in str(exc):
                        raise
                    time.sleep(2**attempt)
            for i, tensor in zip(missing, result, strict=True):
                torch.save(tensor.clone(), paths[i])
        for (q, _), path in zip(batch, paths):
            rows = torch.load(path, weights_only=True).reshape(48, 1024).tolist()
            gold = q["intermediate"].strip().lower()
            others = {s.strip().lower() for s in q["options"]} - {gold}
            ranks = []
            for v, row in enumerate(rows):
                tokens = list(map(text, row))
                rank = tokens.index(gold)+1 if gold in tokens else 1025
                wrong = next((i for i,t in enumerate(tokens,1) if t in others),1025)
                ranks.append((rank,v,wrong))
            print(q["id"],gold,min(ranks),[v for r,v,w in ranks if r<=10 and r<w],
                  "late",min(ranks[43:]))


if __name__ == "__main__":
    main()
