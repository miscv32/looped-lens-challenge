from huggingface_hub import try_to_load_from_cache
import argparse
import hashlib
import json
import resource
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import nnsight
import torch
from safetensors.torch import load_file, save_file



ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.activations.loader import DATA, Activations, blocks
from experiments.dataset.build_eval import SIZE as COUNT
from runner.lens import model_inputs, token_strings, visit_address

MODEL = "thinkingmachines/Inkling-2-Mini"
QUESTIONS = ROOT / "experiments/dataset/generated/evaluation/public/questions.jsonl"
SHAPE = [COUNT, 48, 2304]


def capture(model, inputs, addresses, pilot):
    with model.session(remote=True):
        rows = []
        with torch.no_grad():
            for tensors, position in inputs:
                with model.trace(tensors) as tracer:
                    states = []
                    for layer, run in addresses:
                        for _ in tracer.iter[run]:
                            given = model.model.language_model.layers[layer].inputs[0]
                            states.append(given[0][0, position].detach().clone().cpu())
                            if pilot:
                                states.append(given[1][0, position].detach().clone().cpu())
                rows.append(states)
        result = nnsight.save(rows if pilot else torch.stack([torch.stack(row) for row in rows]))
    return result


def validate(h, count):
    if list(h.shape) != [count, 48, 2304] or h.dtype != torch.bfloat16 or not h.is_contiguous():
        raise ValueError((h.shape, h.dtype))
    if not torch.isfinite(h).all():
        raise ValueError("Nonfinite state")


def verify(rows):
    h = torch.stack([torch.stack(row[::2]) for row in rows])
    validate(h, len(rows))
    for states, row in zip(h, rows):
        assert len(row) == 96
        for v, actual in enumerate(row[1::2]):
            if actual.dtype != h.dtype or not torch.equal(actual, blocks(states, v)):
                raise ValueError(f"Block mismatch at {v}: {actual.shape}")
        for v in range(7, 18):
            assert not torch.equal(states[v], states[v+12])
            assert not torch.equal(states[v+12], states[v+24])
    return h


def prepare():
    model = nnsight.TransformersModel(MODEL, task="image-text-to-text")
    config = model.config.text_config
    addresses = [visit_address(config, i) for i in range(48)]
    assert addresses == ([(i, 0) for i in range(6)] +
                         [(i, r) for r in range(3) for i in range(6, 18)] +
                         [(i, 0) for i in range(18, 24)])
    assert config.num_hidden_layers == 24 and config.hidden_size == 2304
    assert config.n_layers_per_attn_res_block == 6
    raw = QUESTIONS.read_bytes()
    questions = list(map(json.loads, raw.splitlines()))
    ids = [q["id"] for q in questions]
    assert len(set(ids)) == len(ids) == COUNT
    inputs = []
    for q in questions:
        tensors = model_inputs(model, q)
        pos = q["read_position"]
        tokens = tensors["input_ids"][0]
        assert pos == len(tokens)-1 and token_strings(model.tokenizer, [tokens[pos].item()])[0] == q["read_token"], q["id"]
        inputs.append((tensors, pos))
    meta = dict(ids=ids, model=MODEL, revision=Path(try_to_load_from_cache(MODEL,"config.json")).parent.name,
                config_sha256=hashlib.sha256(model.config.to_json_string().encode()).hexdigest(),
                dataset_sha256=hashlib.sha256(raw).hexdigest(), shape=SHAPE, dtype="bfloat16",
                visits=list(range(48)), layer_run=[list(a) for a in addresses],
                versions={p: version(p) for p in ("torch","transformers","safetensors","nnsight")})
    print("Local checks passed", SHAPE, torch.Size(SHAPE).numel()*2, meta["revision"])
    return model, inputs, addresses, meta


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def request(model, inputs, addresses, indices, pilot):
    selected = [inputs[i] for i in indices]
    start = time.monotonic()
    for attempt in range(3):
        with (DATA/"requests.log").open("a") as log:
            print(time.time(), indices[0], len(indices), file=log)
        try:
            result = capture(model, selected, addresses, pilot)
            break
        except Exception as error:
            if attempt == 2 or not any(s in str(error).lower() for s in
                                       ("timeout", "timed out", "connection", "502", "503", "504", "429")):
                raise
            time.sleep(5 * 2**attempt)
    elapsed = time.monotonic()-start
    h = verify(result) if pilot else result
    validate(h, len(indices))
    print(f"{len(indices)} rows {elapsed:.2f}s {h.nbytes} h bytes "
          f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} KiB")
    tmp = DATA/"batch.tmp"
    save_file({"h": h, "indices": torch.tensor(indices)}, tmp)
    tmp.replace(DATA/("pilot.safetensors" if pilot else f"batch-{indices[0]}.safetensors"))
    return h


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=64, choices=range(1,101))
    args = parser.parse_args()
    torch.set_num_threads(4)
    start = time.monotonic()
    DATA.mkdir(parents=True, exist_ok=True)
    model, inputs, addresses, meta = prepare()
    manifest = DATA/"manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != meta:
            raise ValueError("Incompatible collection")
    elif list(DATA.glob("*.safetensors")):
        raise ValueError("Missing manifest")
    else:
        write_json(manifest, meta)
    final = DATA/"h.safetensors"
    if final.exists() and (DATA/"metadata.json").exists():
        check_final(meta)
        return
    pilot = DATA/"pilot.safetensors"
    if not pilot.exists():
        indices = [0, COUNT // 2, next(i for i, q in enumerate(meta["ids"]) if "arithmetic" in q)]
        request(model, inputs, addresses, indices, True)
    h = torch.empty(SHAPE, dtype=torch.bfloat16)
    remaining = set(range(COUNT))
    for path in [pilot, *DATA.glob("batch-*.safetensors")]:
        saved = load_file(path)
        indices = saved["indices"].tolist()
        validate(saved["h"], len(indices))
        for i in indices:
            remaining.remove(i)
        h[indices] = saved["h"]
    todo = sorted(remaining)
    done = 0
    while done < len(todo):
        size = min(16, args.batch_size) if len(todo)==COUNT-3 and not done else args.batch_size
        indices = todo[done:done+size]
        h[indices] = request(model, inputs, addresses, indices, False)
        done += len(indices)
        elapsed = time.monotonic()-start
        rate = done/elapsed
        left = len(todo)-done
        print(f"{COUNT-left}/{COUNT} {elapsed:.1f}s {rate:.2f} rows/s ETA {left/rate:.1f}s")
    validate(h, COUNT)
    save_file({"h": h}, DATA/"final.tmp")
    (DATA/"final.tmp").replace(final)
    write_json(DATA/"metadata.json", dict(meta, collected=datetime.now(timezone.utc).isoformat(),
                                         sha256=hashlib.sha256(final.read_bytes()).hexdigest()))
    check_final(meta, h)
    for path in [pilot, *DATA.glob("batch-*.safetensors")]:
        path.unlink()


def check_final(meta, original=None):
    data = Activations()
    assert all(data.metadata[k] == v for k,v in meta.items())
    assert data.metadata["sha256"] == hashlib.sha256((DATA/"h.safetensors").read_bytes()).hexdigest()
    validate(data.h, COUNT)
    assert original is None or torch.equal(original, data.h)
    for i, q in enumerate(meta["ids"]):
        for v in range(48):
            state, prior = data.get(q, v)
            assert torch.equal(state, data.h[i,v]) and torch.equal(prior, blocks(data.h[i],v))
    print("Final checks passed")


if __name__ == "__main__":
    main()
