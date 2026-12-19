"""Time a small matched slice against a saved wide J++ shard."""
import json
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from experiments.tuned.jpp import remote_sums
from experiments.tuned.run import OUT, MODEL, JLENS_VISITS, windows


def main():
    import nnsight
    from runner.lens import visit_address

    model = nnsight.TransformersModel(MODEL, task="image-text-to-text")
    visits = JLENS_VISITS["jpp-wide"]
    addresses = [visit_address(model.config.text_config, v) for v in visits]
    path, = (OUT / ".checkpoints" / "jpp-wide").glob("*/part-0-1-0-576.safetensors")
    labels = load_file(path.parent / "routing.safetensors")["labels"][:, :1].numpy().copy()
    tokens = windows(model.tokenizer, 1, 0, 128, 0).numpy()
    for batch in (8, 4):
        t = time.monotonic()
        result = remote_sums(MODEL, tokens, addresses, batch, labels, 0, 96)
        print("batch", batch, "seconds", time.monotonic() - t)
        with safe_open(path, framework="pt") as f:
            for v, matrix in zip(visits, result, strict=True):
                ref = f.get_tensor(str(v))[:, :96]
                print(v, "cos", torch.nn.functional.cosine_similarity(ref.flatten(),matrix.flatten(),dim=0).item(),
                      "relative error", ((ref-matrix).norm()/ref.norm()).item())


if __name__ == "__main__":
    main()
