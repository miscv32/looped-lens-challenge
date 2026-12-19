"""Select the original 100 J++ development prompts independently of evaluation weights."""
import json
import random
from collections import defaultdict

import torch


FIT_QUOTAS = {
    "misspell": 20, "paired_geography": 20,
    "user_modeling": 12, "poetry": 12, "association": 12, "wrong_intermediate": 4,
    "arithmetic_intermediates": 5, "chain_intermediates": 5,
    "knowledge_cutoff": 2, "multilingual": 2, "multihop_multilingual": 2,
    "model_multihop": 1, "multilingual_st": 1, "multihop_st": 1, "basic_readout_st": 1,
}


def select(rows, tokenizer, seed, quotas):
    rng = random.Random(seed)
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        family = row["family"]
        sample = row.get("groups", {}).get("sample", row["id"])
        groups[family][sample].append(row)

    ids, targets = [], []
    for family, quota in quotas.items():
        samples = list(groups[family].values())
        rng.shuffle(samples)
        remaining = quota
        for sample in samples:
            if len(sample) > remaining:
                continue
            pairs = []
            for row in sample:
                word = row["intermediate"].strip()
                variants = [tokenizer.encode(prefix + word, add_special_tokens=False)
                            for prefix in ("", " ")]
                tokens = [v[0] for v in variants if len(v) == 1]
                if not tokens:
                    break
                pairs.append([tokens[0], tokens[-1]])
            else:
                ids.extend(row["id"] for row in sample)
                targets.extend(pairs)
                remaining -= len(sample)
                if not remaining:
                    break
        if remaining:
            raise ValueError(f"Insufficient single-token examples for {family}")
    return ids, torch.tensor(targets)


def benchmark_development(tokenizer, seed, visits, model_id):
    from experiments.activations.loader import Activations
    from experiments.benchmark.validate import check_inputs
    from experiments.dataset.score_eval import DEST

    check_inputs()
    cache = Activations()
    if cache.metadata["model"] != model_id:
        raise ValueError("Benchmark activations use a different model")
    with (DEST / "private/questions.jsonl").open() as file:
        ids, targets = select(map(json.loads, file), tokenizer, seed, FIT_QUOTAS)
    states = cache.h[[cache.rows[uid] for uid in ids]][:, visits].contiguous()
    return ids, targets, FIT_QUOTAS, states, cache.metadata["sha256"]
