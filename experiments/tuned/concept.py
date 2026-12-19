"""Learn which projected words express a latent concept, without token IDs as predictors."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file, save_file

from experiments.benchmark.adaptive import documents
from experiments.benchmark.language import inputs, VISITS
from experiments.dataset.build_eval import DEST
from experiments.router import load_classifier, classify, CLASSES
from experiments.tuned.run import OUT

NAMES = ("concept-grammar", "concept-echo", "concept-contrast", "concept-chorus")
ROUTER = "task-v1"
CACHE = OUT / ".concept"
FOLDS = 5


def lexical(words):
    """Estimate grammatical roles from Pile-10k, with smoothed counts."""
    total, caps, article, subject, infinitive, modifier, nominal = [Counter() for _ in range(7)]
    for doc in documents():
        raw = re.findall(r"[A-Za-z]+|[.!?,;:]", doc)
        low = [w.lower() for w in raw]
        total.update(low)
        caps.update(w.lower() for w in raw if w.istitle())
        for a, b, c in zip(low, low[1:], low[2:]):
            if a in {"a", "an", "the", "my", "their", "his", "her", "our", "this"}:
                article[b] += 1
                if c in {".", ",", "is", "of", "in", "and", "was", "to", "for"}:
                    nominal[b] += 1
            if a in {"to", "can", "will", "would", "should", "could"}:
                infinitive[b] += 1
            if c in {"is", "was", "has", "had", "does"}:
                subject[b] += 1
            if a in {"very", "more", "most", "so", "quite"}:
                modifier[b] += 1
    phone = Path("/usr/share/pocketsphinx/model/en-us/cmudict-en-us.dict")
    vowels = set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
    syllables = {}
    for line in phone.read_text().splitlines():
        word, *sounds = line.split()
        syllables[word] = sum(s in vowels for s in sounds)
    rows = []
    for token in words:
        w = token.strip().lower()
        n = total[w]
        rows.append([len(w), w.isalpha(), w.isascii(), token.startswith(" "), token.strip().istitle(),
                     w in syllables, syllables.get(w, 0), w.endswith("s"), w.endswith("ing"),
                     w.endswith("ed"), w.endswith("ly"), w.endswith(("er", "or", "ist", "ian")),
                     n, *(c[w] for c in (caps, article, subject, infinitive, modifier, nominal))])
    x = torch.tensor(rows, dtype=torch.float)
    x[:, 13:] = ((x[:, 13:] + .25) / (x[:, 12:13] + 10)).log()
    x[:, 12] = x[:, 12].log1p()
    return x


def stem(word):
    for suffix in ("ing", "ers", "er", "ed", "es", "s", "ly", "al", "ion"):
        if word.endswith(suffix) and len(word) >= len(suffix) + 4:
            return word[:-len(suffix)]
    return word


def codes(words):
    keys = {}
    return torch.tensor([keys.setdefault(w, len(keys)) for w in words])


def prepare():
    CACHE.mkdir(exist_ok=True)
    tokenizer, hidden, c, ids, practice, meta, training, digest = inputs()
    words = [tokenizer.decode([i]) for i in range(len(tokenizer))]
    groups = [t.strip().lower() for t in words]
    path = CACHE / "vocab.safetensors"
    if not path.exists():
        print("Estimating lexical features")
        save_file(dict(lexical=lexical(words), group=codes(groups),
                       stem=codes(map(stem, groups)), prefix=codes(w[:4] for w in groups)), path)
    vocab = load_file(path)
    vocab["words"] = groups
    router = load_classifier(ROUTER)
    semantic = classify(hidden[:, [0,30,36,42]], 43, router) == CLASSES.index("semantic")
    return tokenizer, c, ids, practice, meta, training, digest, groups, vocab, semantic


def questions(ids):
    rows = {q["id"]: q for q in map(json.loads, (DEST / "private/questions.jsonl").read_text().splitlines())}
    gold = [rows[uid]["intermediate"].strip().lower() for uid in ids]
    fold = torch.tensor([int(hashlib.sha256(w.encode()).hexdigest(), 16) % FOLDS for w in gold])
    return gold, fold


def support(group, mass):
    """Sum evidence for related candidates within a single layer visit."""
    keys, order = group.sort(-1)
    runs = torch.ones_like(keys)
    runs[..., 1:] = (keys[..., 1:] != keys[..., :-1]).long()
    index = (runs.cumsum(-1) - 1).scatter(-1, order, runs.cumsum(-1) - 1)
    return torch.zeros_like(mass).scatter_add_(-1, index, mass).gather(-1, index)


def features(name, c, vocab):
    idx = c["indices"].long()
    v = c["values"].float()
    gap = v - v[..., :1]
    rank = torch.arange(1, v.size(-1)+1).float().log().expand_as(v)
    visit = torch.arange(len(VISITS)).float()[None, :, None].expand_as(v)
    features = [gap, rank, visit]
    if name != "concept-grammar":
        for key in ("group", "stem", "prefix"):
            g = vocab[key][idx]
            mass = (-rank * .5).exp()
            features.extend([support(g, mass) - mass, support(g, torch.ones_like(mass)).log()])
    if name == "concept-chorus":
        # Compute a rhyme class from the last vowel and following sounds.
        # Give unknown words singleton classes, never a shared unknown rhyme.
        phone = Path("/usr/share/pocketsphinx/model/en-us/cmudict-en-us.dict")
        endings = {}
        for line in phone.read_text().splitlines():
            word, *sounds = line.split()
            for i in reversed(range(len(sounds))):
                if sounds[i][0] in "AEIOU":
                    endings[word] = tuple(sounds[i:])
                    break
        vocab["rhyme"] = codes(endings.get(w, w) for w in vocab["words"])
        rhyme = vocab["rhyme"][idx]
        g = vocab["group"][idx]
        for weights in (mass, torch.ones_like(mass)):
            features.append((support(rhyme, weights) - support(g, weights)).clamp_min(0).log1p())
        # Adapt to language and output format using the local candidate pool.
        lexical = vocab["lexical"][idx[..., :32]]
        for column in (1, 2, 3, 4, 5, 6, 12):
            features.append(lexical[..., column].mean(-1, keepdim=True).expand_as(v))
    return torch.cat((torch.stack(features, -1), vocab["lexical"][idx]), -1)


def background(indices, mask, size):
    # Expected presence in the same visit's shortlist across training contexts.
    bg = torch.zeros(len(VISITS), size)
    for row, ids in zip(bg, indices[mask].transpose(0, 1)):
        row.copy_(torch.bincount(ids.flatten(), minlength=size).float().log1p())
    return bg


def add_background(x, indices, bg):
    levels = torch.arange(len(VISITS))[None, :, None]
    return torch.cat([x, bg[levels, indices][..., None]], -1)


def model(width):
    return nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 1))


def fit(x, positive):
    # Multiple case and whitespace variants may all name the same concept.
    active = positive.any(-1)
    x, positive = x[active], positive[active]
    mean, std = x.mean((0, 1)), x.std((0, 1)).clamp_min(.1)
    x = ((x - mean) / std).clamp(-6, 6)
    net = model(x.size(-1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.015, weight_decay=.05)
    for epoch in range(10):
        for batch in torch.randperm(len(x)).split(128):
            logits = net(x[batch]).squeeze(-1)
            loss = -logits.log_softmax(-1).masked_fill(~positive[batch], -torch.inf).logsumexp(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return dict(mean=mean, std=std, **net.state_dict())


def run(name):
    torch.manual_seed(42)
    _, c, ids, practice, meta, _, digest, groups, vocab, semantic = prepare()
    gold, folds = questions(ids)
    n = len(ids)
    x = features(name, {k: v[:n] for k, v in c.items()}, vocab)
    idx = c["indices"][:n].long()
    mapping = {key: group for key, group in zip(groups, vocab["group"].tolist())}
    positive = vocab["group"][idx] == torch.tensor([mapping.get(w, -1) for w in gold])[:, None, None]
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    for fold in range(FOLDS + 1):
        mask = (folds != fold) & semantic[:n]
        print("Fit", fold, "questions", int(mask.sum()), "positive lists", int(positive[mask].any(-1).sum()))
        if name == "concept-contrast":
            bg = background(idx, mask, len(groups))
            params = fit(add_background(x[mask], idx[mask], bg), positive[mask])
            params["background"] = bg
        else:
            params = fit(x[mask], positive[mask])
        save_file(params, folder / f"{fold}.safetensors")
    (folder / "fit.json").write_text(json.dumps(dict(router=ROUTER, folds=FOLDS,
        dataset_sha256=meta["dataset_sha256"], base_sha256=digest, seed=42), indent=2))
