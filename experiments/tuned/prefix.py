"""Export an even prefix of the diverse fit without touching live training."""
import argparse
import hashlib
import json

import torch
from safetensors.torch import load_file

from experiments.tuned.run import OUT, JLENS_VISITS, MODEL, DATASET, REVISION, windows
from experiments.tuned.scale import digest
from tempfile import TemporaryDirectory
from pathlib import Path
from safetensors.torch import save_file


def export(count):
    import nnsight
    model = nnsight.TransformersModel(MODEL, task="image-text-to-text")
    tokens = windows(model.tokenizer, 100, 0, 128, 0)
    source = "jlens-diverse-100"
    visits = JLENS_VISITS[source]
    args = dict(name=source, visits=visits, steps=100, dim_batch=4, seed=0, length=128)
    data = dict(args=args, tokens_sha256=digest(tokens), model=MODEL, dataset=DATASET, revision=REVISION)
    key = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    folder = OUT / ".checkpoints" / source / key
    target = OUT / f"jlens-diverse-{count}"
    weights = {}
    for start in range(0, count, 2):
        part = load_file(folder / f"windows-{start}-{start+2}.safetensors")
        for v in visits:
            if not start:
                weights[f"{v}.weight"] = torch.zeros_like(part[str(v)])
                weights[f"{v}.bias"] = torch.zeros(2304)
            weights[f"{v}.weight"].add_(part[str(v)], alpha=2/count)
    args.update(name=target.name, steps=count)
    data.update(lens="j_lens", decoder="jlens-v3", tokens_sha256=digest(tokens[:count]))
    with TemporaryDirectory(dir=OUT) as tmp:
        staged = Path(tmp)
        save_file(weights, staged / "lens.safetensors")
        (staged / "run.json").write_text(json.dumps(data, indent=2))
        staged.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", type=int, choices=range(2, 100, 2))
    export(parser.parse_args().count)
