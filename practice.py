"""Run local practice with an explicit checkpoint or the newest mlp* weights."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from runner.lens import load_entry
from submission.lenses import make_mlp

ROOT = Path(__file__).resolve().parent


def prepare(folder, source=None):
    if source is None:
        candidates = [*ROOT.glob("mlp*.checkpoint.pt"), *ROOT.glob("mlp*.safetensors")]
        if not candidates:
            raise FileNotFoundError("No mlp checkpoint or safetensors file found")
        source = max(candidates, key=lambda p: p.stat().st_mtime_ns)
    entry = shutil.copytree(ROOT / "submission", folder / "submission", ignore=shutil.ignore_patterns("__pycache__"))
    if source.suffix == ".pt":
        state = torch.load(source, map_location="cpu", weights_only=True)
        if state["visits"] != load_entry(entry / "submission.yaml")[1]:
            raise ValueError("Checkpoint visits differ from submission.yaml")
        weights = state["weights"]
        print(f"Using {source.name} at epoch {len(state['losses'])}", flush=True)
    else:
        weights = load_file(source)
        print(f"Using {source.name}", flush=True)
    make_mlp(residual="residual" in weights).load_state_dict(weights)
    snapshot = folder / "mlp.safetensors"
    save_file(weights, snapshot)
    lens = entry / "lenses.py"
    code = lens.read_text()
    if "_weights = {}" not in code:
        raise ValueError("Expected the MLP weight cache in submission/lenses.py")
    lens.write_text(code.replace("_weights = {}", f"from safetensors.torch import load_file\n_weights = load_file({str(snapshot)!r})", 1))
    return entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, nargs="?")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        entry = prepare(Path(tmp), args.weights)
        sys.exit(subprocess.call([sys.executable, "submit.py", "--local", "--submission", str(entry)], cwd=ROOT))
