"""One language readout shared by Inkling visits 43–47."""
import argparse
import hashlib
import json
import random
import tarfile
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

DATA = Path(__file__).parent / "data"
ARCHIVE = DATA / "massive.tar.gz"
URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
VISITS = list(range(43, 48))
BATCH = 64
MODEL = "thinkingmachines/Inkling-2-Mini"


def sample(records, train, test):
    # The same source id occurs in multiple translations. Keep official partitions.
    pools = defaultdict(dict)
    for row in records:
        split = row["partition"]
        text = " ".join(row["utt"].split())
        if split in ("train", "test") and 8 <= len(text) <= 140 and sum(map(str.isalpha, text)) >= 5:
            lang = row["locale"].split("-")[0]
            pools[lang, split].setdefault(text.casefold(), text)
    rng = random.Random(42)
    rows = []
    for lang in sorted({lang for lang, _ in pools}):
        used = set()
        for split, count in (("train", train), ("test", test)):
            pool = pools[lang, split]
            keys = rng.sample(sorted(pool.keys() - used), count)
            used.update(keys)
            for i, key in enumerate(keys):
                text = pool[key]
                if i % 2:
                    text = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                            "<|message_user|><|content_text|>" + text + "<|end_message|><|message_model|>")
                rows.append(dict(language=lang, split=split, chat=bool(i % 2), model_input=text))
    rng.shuffle(rows)
    return rows


def records():
    import requests

    if not ARCHIVE.exists():
        tmp = ARCHIVE.with_suffix(".part")
        with requests.get(URL, stream=True, timeout=90) as response, tmp.open("wb") as out:
            response.raise_for_status()
            for chunk in response.iter_content(1024 * 1024):
                out.write(chunk)
        tmp.replace(ARCHIVE)
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            if member.isfile() and member.name.endswith(".jsonl"):
                yield from map(json.loads, archive.extractfile(member))


def prepare(train, test):
    if min(train, test) < 2:
        raise ValueError("Need at least two examples per language per split")
    rows = sample(records(), train, test)
    languages = sorted({r["language"] for r in rows})
    if len(languages) < 50:
        raise ValueError(f"Incomplete corpus: {languages}")
    raw = json.dumps(rows, ensure_ascii=False).encode()
    folder = DATA / hashlib.sha256(raw).hexdigest()[:16]
    folder.mkdir(exist_ok=True)
    (folder / "rows.json").write_bytes(raw)
    (DATA / "current").write_text(folder.name)
    print(len(rows), "prompts,", len(languages), "languages:", *languages)
    print(folder)


def batches(folder, rows):
    for start in range(0, len(rows), BATCH):
        yield folder / f"{start:06}.safetensors", rows[start:start+BATCH]


def collect(folder, rows):
    import nnsight
    from experiments.activations.collect import capture
    from runner.lens import model_inputs, visit_address

    model = nnsight.TransformersModel(MODEL, task="image-text-to-text")
    addresses = [visit_address(model.config.text_config, v) for v in VISITS]
    for path, batch in batches(folder, rows):
        if path.exists():
            continue
        inputs = [model_inputs(model, row) for row in batch]
        pairs = [(x, x["input_ids"].shape[1] - 1) for x in inputs]
        h = capture(model, pairs, addresses, False)
        if h.shape != (len(batch), len(VISITS), 2304) or not torch.isfinite(h).all():
            raise ValueError(f"Bad activation batch {path}")
        tmp = path.with_suffix(".tmp")
        save_file({"h": h}, tmp)
        tmp.replace(path)
        print(path.name, len(batch), "saved", flush=True)


def features(h, center):
    return F.normalize(F.normalize(h.float(), dim=-1) - center, dim=-1)


def predict(h, visit, weights):
    """Raw language logits for one visit. Move weights to h.device once before use."""
    x = features(h, weights["center"][VISITS.index(visit)])
    return F.linear(x, weights["weight"], weights["bias"])


def train_probe(h, labels, classes):
    center = F.normalize(h.float(), dim=-1).mean(0)
    x = features(h, center).flatten(0, 1)
    y = labels.repeat_interleave(len(VISITS))
    torch.manual_seed(42)
    head = torch.nn.Linear(x.size(-1), classes)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.03)
    for epoch in range(30):
        for idx in torch.randperm(len(x)).split(256):
            loss = F.cross_entropy(head(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 5 == 4:
            print("epoch", epoch + 1, "last batch loss", round(loss.item(), 4))
    return dict(center=center, **head.state_dict())


def report(name, h, labels, weights, languages):
    predictions = torch.stack([predict(h[:, j], v, weights).argmax(-1)
                               for j, v in enumerate(VISITS)], dim=1)
    correct = predictions == labels[:, None]
    def accuracy(mask):
        return [round(x, 4) for x in correct[mask].float().mean(0).tolist()]
    overall = accuracy(slice(None))
    print(name, len(h), overall)
    return dict(n=len(h), accuracy=overall, by_language={
        languages[i]: accuracy(labels == i) for i in labels.unique().tolist()
    })


def run(folder, rows, train):
    languages = sorted({r["language"] for r in rows})
    labels = torch.tensor([languages.index(r["language"]) for r in rows])
    fit = torch.tensor([r["split"] == "train" for r in rows])
    chat = torch.tensor([r["chat"] for r in rows])
    h = torch.cat([load_file(path)["h"] for path, _ in batches(folder, rows)])
    path = folder / "probe.safetensors"
    if train:
        weights = train_probe(h[fit], labels[fit], len(languages))
        save_file(weights, path, metadata={"languages": json.dumps(languages),
                                          "visits": json.dumps(VISITS), "model": MODEL})
    weights = load_file(path)
    print("visits", VISITS)
    results = dict(visits=VISITS, languages=languages)
    for name, mask in [("test", ~fit), ("plain", ~fit & ~chat), ("chat", ~fit & chat)]:
        results[name] = report(name, h[mask], labels[mask], weights, languages)

    from experiments.activations.loader import Activations, DATA as CACHE
    questions = DATA.parents[1] / "dataset/generated/evaluation/private/questions.jsonl"
    if questions.exists() and (CACHE / "metadata.json").exists():
        cache = Activations()
        spelling = [q for q in map(json.loads, questions.read_text().splitlines())
                    if q["family"] == "misspell"]
        x = cache.h[[cache.rows[q["id"]] for q in spelling]][:, VISITS]
        y = torch.tensor([languages.index(q["language"]) for q in spelling])
        results["spelling"] = report("spelling", x, y, weights, languages)
    (folder / "metrics.json").write_text(json.dumps(results, indent=2))
    print(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "collect", "train", "eval"])
    parser.add_argument("--train-per-language", type=int, default=64)
    parser.add_argument("--test-per-language", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(4)
    DATA.mkdir(exist_ok=True)
    if args.stage == "prepare":
        return prepare(args.train_per_language, args.test_per_language)
    folder = DATA / (DATA / "current").read_text().strip()
    rows = json.loads((folder / "rows.json").read_text())
    if args.stage == "collect":
        return collect(folder, rows)
    run(folder, rows, args.stage == "train")


if __name__ == "__main__":
    main()
