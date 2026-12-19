"""Run independent J-lens sessions in isolated processes and merge on disk."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import multiprocessing
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from experiments.tuned.jlens import fit_jlens


def remote_part(repo, rows, addresses, batch, same_position=False):
    import nnsight

    model = nnsight.TransformersModel(repo, task="image-text-to-text")
    return fit_jlens(model, torch.from_numpy(rows), addresses, batch, same_position)


def save_part(path, rows, data, addresses, width, fit, labels=None):
    # Report failures immediately, even while the parent waits for other workers.
    try:
        _save_part(path, rows, data, addresses, width, fit, labels)
    except Exception as exc:
        log = path.with_suffix(".error.log")
        try:
            log.write_text(traceback.format_exc())
        except OSError:
            traceback.print_exc()
        print(f"Failed {path.stem}: {exc} (see {log})", flush=True)
        raise


def _save_part(path, rows, data, addresses, width, fit, labels):
    torch.set_num_threads(1)
    print(f"Starting {path.stem} ({len(rows)} windows)", flush=True)
    options = {"same_position": True} if data["args"].get("same_position") else {}
    shape = (width, width)
    if labels is not None:
        options["labels"] = labels
        shape = (8, width, width)
    matrices = fit(data["model"], rows, addresses, data["args"]["dim_batch"], **options)
    weights = {}
    for visit, matrix in zip(data["args"]["visits"], matrices, strict=True):
        if matrix.shape != shape or not torch.isfinite(matrix).all():
            raise ValueError(f"Invalid Jacobian for visit {visit} in {path.stem}")
        weights[str(visit)] = matrix.float().contiguous()
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        save_file(weights, staged)
        staged.replace(path)
    print(f"Saved {path.stem}", flush=True)


def checkpoint_folder(root, data):
    # Keep scheduling choices out of the key so retries can change concurrency.
    key = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    folder = root / ".checkpoints" / data["args"]["name"] / key
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def run_parts(folder, data, tokens, addresses, size, jobs, width, fit, labels=None):
    parts = []
    for start in range(0, len(tokens), size):
        stop = min(start + size, len(tokens))
        parts.append((folder / f"windows-{start}-{stop}.safetensors", start, stop))
    missing = [part for part in parts if not part[0].exists()]
    print(f"Reusing {len(parts)-len(missing)}/{len(parts)} jobs, concurrency {jobs}", flush=True)
    if missing:
        # nnsight sessions have process-local tracing state. Never share a model
        # between threads or fork a live tokenizer.
        with ProcessPoolExecutor(max_workers=min(jobs, len(missing)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            pending = set()
            remaining = iter(missing)
            while True:
                for path, start, stop in remaining:
                    rows = tokens[start:stop].numpy().copy()
                    subset = None if labels is None else labels[:, start:stop].numpy().copy()
                    pending.add(pool.submit(save_part, path, rows, data, addresses, width, fit, subset))
                    if len(pending) == jobs:
                        break
                if not pending:
                    break
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()  # Stop scheduling on failure. In-flight jobs can still save.

    return parts


def fit_jobs(root, data, tokens, addresses, size, jobs, *, width=2304, fit=remote_part):
    folder = checkpoint_folder(root, data)
    parts = run_parts(folder, data, tokens, addresses, size, jobs, width, fit)
    # Each session returns means. A partial final job has proportionally less weight.
    visits = data["args"]["visits"]
    sums = [torch.zeros(width, width, dtype=torch.float32) for _ in visits]
    for path, start, stop in parts:
        weights = load_file(path)
        for visit, acc in zip(visits, sums):
            acc.add_(weights[str(visit)], alpha=stop-start)
    return [acc.div_(len(tokens)) for acc in sums]
