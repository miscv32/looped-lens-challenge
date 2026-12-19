"""Extend the 50-window J-lens with two NDIF slots and a rolling prefix mean."""
import argparse
import fcntl
import hashlib
import json
import multiprocessing
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from experiments.benchmark.tuned import load_training
from experiments.tuned.jobs import save_part, remote_part
from experiments.tuned.run import OUT, MODEL, DATASET, REVISION, windows

SIZE = 25
LIMIT = 6400
VISITS = list(range(43, 48))
WORK = OUT / ".checkpoints" / "jlens-v3-scale"
ROOT = Path(__file__).resolve().parents[2]


def digest(tokens):
    return hashlib.sha256(tokens.numpy().tobytes()).hexdigest()


def prepare():
    import nnsight
    from runner.lens import visit_address

    data, weights, sha = load_training(OUT / "jlens-v2")
    expected = dict(name="jlens-v2", steps=50, seed=0, length=128, dim_batch=16, visits=VISITS)
    if (data["args"] != expected or data["lens"] != "j_lens" or
            (data["model"], data["dataset"], data["revision"]) != (MODEL, DATASET, REVISION)
            or any(weights[f"{v}.bias"].count_nonzero() for v in VISITS)):
        raise ValueError("Expected the original 50-window v3 base")
    model = nnsight.TransformersModel(MODEL, task="image-text-to-text")
    addresses = [visit_address(model.config.text_config, v) for v in VISITS]
    tokens = windows(model.tokenizer, LIMIT, 0, 128, 0)
    if digest(tokens[:50]) != data["tokens_sha256"]:
        raise ValueError("Base tokens changed")
    data.update(base_sha256=sha, decoder="jlens-v3")
    return data, weights, tokens, addresses


def merge(weights, count, part, size):
    for v in VISITS:
        w = weights[f"{v}.weight"]
        w.lerp_(part[str(v)], size / (count + size))


def checkpoint(path, weights, count):
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        save_file(weights, staged, metadata={"count": str(count)})
        staged.replace(path)


def snapshot(root, data, weights, tokens):
    count = len(tokens)
    name = f"jlens-v3-scale-{count}"
    folder = root / name
    report = dict(data, args=dict(data["args"], name=name, steps=count),
                  tokens_sha256=digest(tokens))
    if folder.exists():
        if json.loads((folder / "run.json").read_text()) != report:
            raise ValueError(f"Conflicting snapshot at {folder}")
    else:
        with TemporaryDirectory(dir=root) as tmp:
            staged = Path(tmp)
            save_file(weights, staged / "lens.safetensors")
            (staged / "run.json").write_text(json.dumps(report, indent=2))
            staged.rename(folder)
    return name


def benchmark(name, deadline):
    remaining = deadline - time.monotonic()
    if remaining < 30:
        print(f"Time budget reached. Run ./benchmark {name}")
        return
    try:
        subprocess.run([ROOT / "benchmark", name], check=True, timeout=min(600, remaining))
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"Benchmark failed ({exc}). Retry ./benchmark {name}")


def worker(path, rows, data, addresses):
    # A shorter fallback session still estimates exactly the same window mean.
    try:
        save_part(path, rows, data, addresses, 2304, remote_part)
    except Exception as exc:
        if "execution timeout" not in str(exc).lower():
            raise
        def split(repo, rows, addresses, batch):
            a, b = rows[:12], rows[12:]
            left = remote_part(repo, a, addresses, batch)
            right = remote_part(repo, b, addresses, batch)
            return [x.lerp(y, len(b)/len(rows)) for x, y in zip(left, right, strict=True)]
        save_part(path, rows, data, addresses, 2304, split)


def run(deadline):
    data, weights, tokens, addresses = prepare()
    folder = WORK / (data["base_sha256"] + "-" + digest(tokens))
    folder.mkdir(exist_ok=True)
    state = folder / "mean.safetensors"
    count = 50
    if state.exists():
        with safe_open(state, framework="pt") as saved:
            count = int(saved.metadata()["count"])
            weights = {k: saved.get_tensor(k) for k in saved.keys()}
    print(f"Starting from {count} windows")
    ctx = multiprocessing.get_context("spawn")
    active = {}
    retries = {}
    next_start = count
    last_eval = None
    try:
        while count < LIMIT:
            path = folder / f"{count}.safetensors"
            if path.exists() and count not in active and len(active) < 2:
                merge(weights, count, load_file(path), SIZE)
                count += SIZE
                checkpoint(state, weights, count)
                path.unlink()
                print(f"Committed {count} windows")
                if count in (100, 200, 400, 800, 1600, 3200, 6400):
                    name = snapshot(OUT, data, weights, tokens[:count])
                    # Reserve one of the two slots for evaluation.
                    benchmark(name, deadline)
                    last_eval = count
                continue
            # Allow one extra completed part when the earlier request is slower.
            while (len(active) < 2 and next_start < min(count + 3*SIZE, LIMIT)
                   and time.monotonic() < deadline - 480):
                if shutil.disk_usage(folder).free < 2 * 1024**3:
                    raise OSError("Less than 2 GiB free")
                path = folder / f"{next_start}.safetensors"
                if next_start not in active and not path.exists():
                    rows = tokens[next_start:next_start+SIZE].numpy().copy()
                    proc = ctx.Process(target=worker, args=(path, rows, data, addresses))
                    proc.start()
                    active[next_start] = proc, time.monotonic()
                next_start += SIZE
            if not active:
                if (folder / f"{count}.safetensors").exists():
                    continue
                break
            for start, (proc, began) in list(active.items()):
                if proc.is_alive() and time.monotonic() < min(deadline - 100, began + 1500):
                    continue
                if proc.is_alive():
                    proc.terminate()
                proc.join()
                del active[start]
                if not (folder / f"{start}.safetensors").exists():
                    if time.monotonic() >= deadline - 480:
                        continue
                    retries[start] = retries.get(start, 0) + 1
                    if retries[start] > 3:
                        raise RuntimeError(f"Repeated failure at {start}, rerun to resume")
                    delay = 60 * retries[start]
                    log = folder / f"{start}.error.log"
                    if log.exists() and "runtime limit reached" in log.read_text().lower():
                        delay = 300
                    print(f"Retrying window {start} in {delay}s")
                    time.sleep(min(delay, max(0, deadline - time.monotonic() - 100)))
                    next_start = min(next_start, start)
            time.sleep(1)
    finally:
        for proc, _ in active.values():
            proc.terminate()
            proc.join()
    if count > 50 and count != last_eval:
        benchmark(snapshot(OUT, data, weights, tokens[:count]), deadline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=5.75)
    args = parser.parse_args()
    if not 0.25 <= args.hours <= 6:
        parser.error("Choose 0.25 to 6 hours")
    torch.set_num_threads(2)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(time.monotonic() + args.hours * 3600)


if __name__ == "__main__":
    main()
