"""Replay visual decoders and the Franken fallback on their respective activation caches."""
import asyncio
import hashlib
import json
import time
from itertools import batched

import torch
from safetensors.torch import load_file

from experiments.benchmark.dashboard import build
from experiments.benchmark.language import VISITS, inputs
from experiments.benchmark.practice import DATASET
from experiments.benchmark.run import OUT, report, save_card
from experiments.benchmark.validate import validate
from experiments.dataset.score_eval import score
from experiments.patch.probe import BATCH, BLOCKS, DATA, PATCHES, split_images, targets
from experiments.patch.zero import metrics
from experiments.patch.offline import ROUTER, readout
from experiments.router import CLASSES, classify, load_classifier
from runner.lens import token_strings
from submission import lenses

BUNDLE = DATA / "zero-442" / "patch-v1.safetensors"


def route(blocks, router):
    visual = classify(blocks, VISITS[0], router) == CLASSES.index("visual")
    return visual & (blocks[..., 0, :].float().norm(dim=-1) < 25)


def paired_recall(hits, reference, truth):
    """Paired bootstrap by image to keep correlated patches together."""
    def per_image(values):
        return values.reshape(-1, PATCHES * truth.shape[-1]).sum(1)
    counts = per_image(truth)
    delta = per_image((hits.float() - reference.float()) * truth)
    draws = torch.randint(len(counts), (5000, len(counts)), generator=torch.Generator().manual_seed(42))
    samples = delta[draws].sum(1) / counts[draws].sum(1).clamp_min(1)
    return dict(delta=float(delta.sum() / counts.sum()), ci95=samples.quantile(torch.tensor([.025, .975])).tolist())


def evaluate_images(tokenizer, weights, experiment, router, base):
    ids, (train, _, test) = split_images(False, zero=True)
    rows = json.loads((DATA / "labels.json").read_text())
    labels = targets(tokenizer, [rows[i][1] for i in ids], train)
    # Test indices refer to the ordered subset, not the full manifest.
    states, indices, routed = [], [], []
    for offset, batch in enumerate(batched(ids, BATCH)):
        start = offset * BATCH * PATCHES
        mask = (test >= start) & (test < start + len(batch) * PATCHES)
        if not mask.any():
            continue
        idx = test[mask] - start
        indices.append(test[mask])
        path = DATA / f"batch-{batch[0]}.safetensors"
        if path.exists():
            h = load_file(path)["h"].flatten(1, 2)
            routed.append(route(h[BLOCKS][:, idx].transpose(0, 1), router))
        else:
            h = load_file(DATA / f"zero-{batch[0]}.safetensors")["h"].flatten(1, 2)
        states.append(h[0, idx])
    x, test = torch.cat(states), torch.cat(indices)
    # All five calls use only block_states[0] in the visit-zero bundle.
    reference = lenses._patch_readout(None, x[:, None], VISITS[0], base)
    pred = reference if experiment == "patch-zero" else readout(experiment, x, weights)
    if pred.shape != (len(test), 10) or (pred.sort().values.diff() == 0).any():
        raise ValueError("Expected ten distinct patch tokens")
    all_hits, all_ref, all_truth = [], [], []
    routes = torch.cat(routed) if routed else torch.empty(0, dtype=torch.bool)
    result = dict(images=len(test) // PATCHES, patches=len(test), routed=int(routes.sum()),
                  routing_samples=len(routes), families={})
    for family, (_, tokens, truth) in labels.items():
        if not torch.equal(tokens, weights[family]):
            raise ValueError(f"Cached {family} vocabulary differs from patch-zero weights")
        hits = (pred[..., None] == tokens).any(1)
        ref = (reference[..., None] == tokens).any(1)
        all_hits.append(hits)
        all_ref.append(ref)
        all_truth.append(truth[test])
        k = min(len(tokens), lenses.PATCH_BUDGET[family])
        baseline = torch.zeros_like(truth[test])
        baseline[:, truth[train].sum(0).topk(k).indices] = 1
        result["families"][family] = dict(metrics(hits, truth[test]),
                                          versus_zero=paired_recall(hits, ref, truth[test]),
                                          k="adaptive" if experiment == "patch-auction" else k,
                                          mean_slots=float(hits.sum(1).float().mean()),
                                          baseline=metrics(baseline, truth[test])["recall"])
    hits, ref, truth = [torch.cat(items, 1) for items in (all_hits, all_ref, all_truth)]
    result["pooled"] = dict(metrics(hits, truth), versus_zero=paired_recall(hits, ref, truth))
    return result


def run(experiment="patch-zero"):
    start = time.monotonic()
    if not BUNDLE.exists():
        raise SystemExit("Missing patch-zero bundle. Run ./train patch-zero first.")
    base = {k: v.item() if k.endswith(".source") else v for k, v in load_file(BUNDLE).items()}
    bundle = BUNDLE if experiment == "patch-zero" else DATA / experiment / "decoder.safetensors"
    if not bundle.exists():
        raise SystemExit(f"Run ./train {experiment} first.")
    weights = base if experiment == "patch-zero" else load_file(bundle)
    router = load_classifier(ROUTER)
    tokenizer, hidden, candidates, ids, practice, meta, training, digest = inputs()
    images = evaluate_images(tokenizer, weights, experiment, router, base)
    folder = OUT / experiment
    folder.mkdir(exist_ok=True)
    blocks = hidden[:, BLOCKS]
    visual = route(blocks, router)
    # Replay the submission's ranking on cached plain, raw, boosted and top-1024 IDs.
    groups = [tokenizer.decode([i]).strip().lower() for i in range(len(tokenizer))]
    for name, questions, offset in (("readouts", ids, 0), ("practice", practice, len(ids))):
        path = folder / f"{name}.jsonl"
        with path.open("w") as out:
            for i, uid in enumerate(questions, offset):
                rows = candidates["ids"][i].tolist()
                lines = []
                for j, visit in enumerate(VISITS):
                    if visual[i] and experiment != "patch-zero":
                        tokens = readout(experiment, blocks[i, 0], weights).tolist()
                    elif visual[i]:
                        tokens = lenses._patch_readout(hidden[i, visit], blocks[i], visit, weights).tolist()
                    else:
                        raw, boosted = rows[5:] if visit == 44 else ([], [])
                        tokens = lenses._rank(rows[j], candidates["indices"][i, j].tolist(), raw, boosted, groups)
                    lines.append(dict(layer=visit, tokens=token_strings(tokenizer, tokens)))
                print(json.dumps(dict(id=uid, readouts=lines), ensure_ascii=False), file=out)
        validate(path, questions, VISITS)

    card = asyncio.run(score(folder / "readouts.jsonl"))
    card["practice"] = asyncio.run(score(folder / "practice.jsonl", dataset=DATASET, weighted=False))["overall"]
    card["patch"] = images
    card["run"].update(experiment=folder.name, lens="routed_lens" if experiment == "patch-zero" else experiment, router=ROUTER, visits=VISITS,
                       base="franken-coverage-clean-nolang", weights_sha256=digest,
                       patch_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),
                       dataset_sha256=meta["dataset_sha256"], seconds=round(time.monotonic()-start, 2),
                       training_overlap=len(set(training["benchmark_ids"]).intersection(ids)),
                       text_patch_routes=int(visual.sum()), text_samples=len(visual))
    save_card(folder / "score.json", card)
    report(card)
    print(f"Text routed to patch decoder (including practice) {int(visual.sum())}/{len(visual)}")
    print(f"Patch routes with visit 42 cached {images['routed']}/{images['routing_samples']}")
    print(f"Decoder only · {images['images']} ADE20K test images · separate from weighted score")
    for family, item in images["families"].items():
        print(f"{family}@{item['k']} recall {item['recall']:.2%}, macro {item['macro_recall']:.2%}, "
              f"frequency baseline {item['baseline']:.2%}")
    print("Pooled recall and paired change from patch-zero", images["pooled"])
    build(OUT)
