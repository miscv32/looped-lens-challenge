"""Collect J-lens calibration statistics without recomputing Jacobians."""
import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from experiments.benchmark.tuned import load_training
from experiments.tuned.jlens import position_bounds
from experiments.tuned.run import OUT, windows


FREQ = {f"jlens-freq-{pct}": pct / 100 for pct in (10, 25, 50, 75, 100)}
CORRECTIONS = set(FREQ) | {"jlens-bias"}
TRAIN_NAMES = {"jlens-bias", "jlens-freq"}


def source_folder(root, name="jlens-v3"):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", name):
        raise ValueError("Invalid source run name")
    if name == "jlens-v3" and not (root / name).exists():
        name = "jlens-v2"
    return root / name


def read_cache(path, metadata):
    if not path.exists():
        return {}
    with safe_open(path, framework="pt") as file:
        if file.metadata() != metadata:
            raise ValueError(f"Stale calibration at {path}. Check the source weights and tokens.")
        return {key: file.get_tensor(key) for key in file.keys()}


def write_cache(path, tensors, metadata):
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        save_file(tensors, staged, metadata=metadata)
        staged.replace(path)


def load_calibration(source, data, digest, kind):
    metadata = {"weights": digest, "tokens": data["tokens_sha256"]}
    stats = read_cache(source / "calibration.safetensors", metadata)
    key = "bias" if kind == "jlens-bias" else "baseline"
    if any(f"{v}.{key}" not in stats for v in data["args"]["visits"]):
        raise ValueError(f"Run ./train {kind} --source {source.name} first")
    return stats


def collect(model, tokens, addresses, first, end):
    import nnsight

    with model.session(remote=True):
        with torch.no_grad():
            rows = []
            for row in tokens:
                ids = row.long().unsqueeze(0)
                with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                                 logits_to_keep=1, use_cache=False) as tracer:
                    states = []
                    for layer, run in addresses:
                        for _ in tracer.iter[run]:
                            h = model.model.language_model.layers[layer].input
                            states.append(h[0, first:end].cpu().clone())
                    target = model.model.language_model.norm.input
                    states.append(target[0, first:end].cpu().clone())
                    rows.append(torch.stack(states))
            result = nnsight.save(torch.stack(rows))
    return result


def biases(rows, visits, weights):
    means = rows.float().mean((0, 2))
    return {f"{v}.bias": means[-1] - weights[f"{v}.weight"] @ means[i]
            for i, v in enumerate(visits)}


def project(rows, index, matrix):
    x = rows[:, index].flatten(0, 1).float()
    return torch.nn.functional.linear(x, matrix).to(rows.dtype)


def sum_logits(model, states):
    import nnsight

    with model.session(remote=True):
        with torch.no_grad():
            norm = model.model.language_model.norm
            logits = model.lm_head(norm(states.to(norm.device))).float()
            result = nnsight.save(model.logit_softcap(logits).sum(0).cpu())
    return result


def mean_logits(model, states):
    total = 0
    for batch in states.split(180):
        total = total + sum_logits(model, batch.clone())
    return total / len(states)


def calibrate(source, kind):
    if not all((source / file).is_file() for file in ("run.json", "lens.safetensors")):
        raise ValueError(f"Missing saved J-lens at {source}")
    data, weights, digest = load_training(source)
    if data.get("lens") != "j_lens":
        raise ValueError("Calibration requires a saved J-lens")
    args = data["args"]
    visits = args["visits"]
    metadata = {"weights": digest, "tokens": data["tokens_sha256"]}
    path = source / "calibration.safetensors"
    stats = read_cache(path, metadata)
    key = "bias" if kind == "jlens-bias" else "baseline"
    missing = [v for v in visits if f"{v}.{key}" not in stats]
    if not missing:
        print("Saved", kind, path)
        return

    rows_path = source / "calibration-rows.safetensors"
    rows = read_cache(rows_path, metadata).get("rows")
    model = None
    if rows is None or kind == "jlens-freq":
        import nnsight
        model = nnsight.TransformersModel(data["model"], task="image-text-to-text")
    if rows is None:
        from runner.lens import visit_address

        tokens = windows(model.tokenizer, args["steps"], 0, args["length"], args["seed"])
        if hashlib.sha256(tokens.numpy().tobytes()).hexdigest() != data["tokens_sha256"]:
            raise ValueError("Training tokens changed")
        addresses = [visit_address(model.config.text_config, v) for v in visits]
        bounds = position_bounds(args["length"], args.get("same_position", False))
        print(f"Collecting {len(tokens)} windows from {source.name}")
        rows = torch.cat([collect(model, chunk.clone(), addresses, *bounds)
                          for chunk in tokens.split(max(1, 6400 // args["length"]))])
        write_cache(rows_path, {"rows": rows}, metadata)

    if kind == "jlens-bias":
        stats.update(biases(rows, visits, weights))
        write_cache(path, stats, metadata)
    else:
        for v in missing:
            print(f"Mean logits for visit {v}")
            states = project(rows, visits.index(v), weights[f"{v}.weight"])
            stats[f"{v}.baseline"] = mean_logits(model, states)
            write_cache(path, stats, metadata)
    print(path)


if __name__ == "__main__":
    for kind in ("jlens-bias", "jlens-freq"):
        calibrate(source_folder(OUT), kind)
