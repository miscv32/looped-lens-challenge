"""Package the two fitted task-v1 heads without training or network access."""
import hashlib
import json

from safetensors.torch import load_file, save_file

from experiments.router import ARTIFACTS, CLASSES
from experiments.router.probe import DATA, MODEL


def main():
    digest = hashlib.sha256((DATA / "rows.json").read_bytes()).hexdigest()
    folder = DATA / digest[:16]
    tensors = {}
    heads = {"visual": (8, 42), "text": (16, 36)}
    for key, (size, visit) in heads.items():
        probe = load_file(folder / f"probe-{size}.safetensors")
        for name in ("center", "weight", "bias"):
            tensors[f"{key}.{name}"] = probe[name][visit].clone()
    path = ARTIFACTS["task-v1"]
    metadata = dict(id="task-v1", model=MODEL, classes=json.dumps(CLASSES),
                    manifest_sha256=digest, heads_size_visit=json.dumps(heads))
    save_file(tensors, path, metadata=metadata)
    print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
