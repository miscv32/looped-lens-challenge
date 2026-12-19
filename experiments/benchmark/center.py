"""Remove an independently measured mean before applying each J-lens."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import torch
from safetensors.torch import load_file, save_file

from experiments.benchmark.timing import ROOT
from experiments.benchmark.tuned import load_training
from experiments.tuned.run import OUT


def center(name):
    data, weights, digest = load_training(OUT / name)
    # Only the 80 direct calculations, excluding every two-step test prompt.
    mean = torch.cat([load_file(ROOT / f"{n}.safetensors")["h"] for n in (0, 30, 60)])[:80].float().mean(0)
    for v in data["args"]["visits"]:
        weights[f"{v}.bias"] = -(weights[f"{v}.weight"] @ mean[v])
    target = OUT / (name + "-center")
    data.update(decoder="jlens-v3", source_sha256=digest, centering="timing single-step 80")
    data["args"]["name"] = target.name
    with TemporaryDirectory(dir=OUT) as tmp:
        staged = Path(tmp)
        save_file(weights, staged / "lens.safetensors")
        (staged / "run.json").write_text(json.dumps(data, indent=2))
        staged.rename(target)


if __name__ == "__main__":
    center(sys.argv[1])
