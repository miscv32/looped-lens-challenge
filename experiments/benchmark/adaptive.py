"""Share one J++ projection per batch within each adjustment sweep."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments.benchmark import pile_idf
from experiments.tuned.run import DATASET, REVISION

BASE = "jpp-benchmark-dev"
VARIANTS = (BASE + "-idf", BASE + "-numbers", BASE + "-idf-numbers")
SETTINGS = dict(corpus=DATASET, revision=REVISION, idf_cap=6, alpha=.5,
                threshold=.02, temperature=.005, boost=5.0)


SWEEP = {f"{BASE}-pile-idf-{pct:02d}": pct / 100 for pct in (5, 10, 25, 50)}
ALL_VARIANTS = (*VARIANTS, *SWEEP)
PILE_SETTINGS = dict(corpus=pile_idf.CORPUS, revision=pile_idf.REVISION,
                     idf_cap=None, strengths=list(SWEEP.values()),
                     threshold=SETTINGS["threshold"], temperature=SETTINGS["temperature"],
                     boost=SETTINGS["boost"])


def pile_codes(freq):
    """The largest smoothed IDF is ln(214671) = 12.28, fitting in seven bits at 0.1 resolution."""
    import numpy as np
    import torch

    tenths = np.rint(10 * np.log((freq["docs"] + 1) / (freq["df"] + 1)))
    if tenths.max() >= 127 or tenths.min() < 0:
        raise ValueError("IDF outside the vocabulary encoding range")
    flags = tenths + 128 * freq["numeric"]
    return torch.from_numpy(np.where(freq["keep"], flags, 255).astype(np.uint8))


def documents():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, "data/train-00000-of-00001-4746b8785c874cc7.parquet",
                           repo_type="dataset", revision=REVISION)
    seen = set()
    for text in pq.read_table(path, columns=["text"])["text"].to_pylist():
        key = " ".join(text.lower().split())
        if key and key not in seen:
            seen.add(key)
            yield text


def features(tokenizer, size, texts):
    """One byte per ID. -1 masks, bit 6 marks decimals, low bits store tenths of IDF."""
    from collections import Counter
    import torch

    keys = [tokenizer.decode([i]).strip().lower() for i in range(size)]
    counts = Counter()
    n = 0
    for n, text in enumerate(texts, 1):
        counts.update({keys[i] for i in tokenizer.encode(text, add_special_tokens=False) if i < size})
    if not n:
        raise ValueError("Empty IDF corpus")
    codes = []
    for key in keys:
        if not any(c.isalnum() for c in key):
            codes.append(-1)
            continue
        idf = min(SETTINGS["idf_cap"], math.log((1+n)/(1+counts[key])))
        codes.append(round(10*idf) + 64*key.isdecimal())
    return torch.tensor(codes, dtype=torch.int8)


@lru_cache(maxsize=1)
def vocabulary(repo, revision, size, folder, *, pile=False):
    if pile:
        return pile_codes(pile_idf.frequencies(repo, revision, size, folder))
    from safetensors.torch import load_file, save_file
    key = hashlib.sha256(json.dumps([repo, revision, size, SETTINGS]).encode()).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"vocab-{key}.safetensors"
    if path.exists():
        return load_file(path)["codes"]
    print("Counting Pile-10k document frequencies")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    codes = features(tokenizer, size, documents())
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        save_file({"codes": codes}, tmp.name)
        Path(tmp.name).replace(path)
    return codes


def project_variants(model, states, codes, settings):
    import nnsight
    import torch

    with model.session(remote=True):
        with torch.no_grad():
            norm = model.model.language_model.norm
            x = states.flatten(0, 1).to(norm.device)
            logits = model.logit_softcap(model.lm_head(norm(x)).float())
            flags = codes.to(logits.device)
            sweep = "strengths" in settings
            masked = flags == 255 if sweep else flags < 0
            logits.masked_fill_(masked, -torch.inf)
            numeric = (flags >= (128 if sweep else 64)) & ~masked
            mass = (logits.softmax(-1) * numeric).sum(-1, keepdim=True)
            boost = settings["boost"] * torch.sigmoid((mass - settings["threshold"]) / settings["temperature"])
            if sweep:
                idf = (flags % 128).float() / 10
                adjusted = logits + boost * numeric
                outputs = []
                for strength in settings["strengths"]:
                    outputs.append((adjusted + strength * idf).topk(30).indices)
                ids = torch.stack(outputs)
            else:
                specificity = (flags % 64).float() * (settings["alpha"] / 10)
                ids = torch.stack([(logits + specificity).topk(30).indices,
                                   (logits + boost * numeric).topk(30).indices,
                                   (logits + specificity + boost * numeric).topk(30).indices])
            result = nnsight.save(ids.reshape(-1, states.shape[0], states.shape[1], 30).cpu())
    return result


def decode_variant(model, states, codes, variant, folder, revision):
    from safetensors.torch import load_file, save_file
    import torch

    settings = PILE_SETTINGS if variant in SWEEP else SETTINGS
    variants = tuple(SWEEP) if variant in SWEEP else VARIANTS
    digest = hashlib.sha256(json.dumps([revision, settings, list(states.shape)]).encode())
    digest.update(codes.numpy().tobytes())
    digest.update(states.contiguous().view(torch.uint8).numpy().tobytes())
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (digest.hexdigest() + ".safetensors")
    if not path.exists():
        ids = project_variants(model, states, codes, settings)
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            save_file({"ids": ids}, tmp.name)
            tmp_path = Path(tmp.name)
        tmp_path.replace(path)
    return load_file(path)["ids"][variants.index(variant)]
