"""Cache the practice set separately from the benchmark activation cache."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments.activations.loader import DATA

DATASET = Path(__file__).resolve().parents[2] / ".leaderboard/data/practice"


def practice_states(model, metadata):
    from safetensors.torch import load_file, save_file
    from experiments.activations.collect import capture, validate
    from runner.lens import model_inputs, token_strings, visit_address

    path = DATASET / "inputs/questions.jsonl"
    if not path.exists() or not (DATASET / "private/questions.jsonl").exists():
        raise FileNotFoundError("Get the practice set with .venv/bin/python submit.py --local first")
    raw = path.read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    ids = [q["id"] for q in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Empty or duplicate practice questions")
    key = hashlib.sha256(raw + json.dumps([metadata["model"], metadata["revision"]]).encode())
    cache = DATA.parent / f"practice-{key.hexdigest()}.safetensors"
    if cache.exists():
        h = load_file(cache)["h"]
        validate(h, len(rows))
        return ids, h

    if model is None:
        import nnsight
        model = nnsight.TransformersModel(metadata["model"], task="image-text-to-text")
    inputs = []
    for q in rows:
        tensors = model_inputs(model, q)
        pos = q["read_position"]
        tokens = tensors["input_ids"][0]
        if pos != len(tokens) - 1 or token_strings(model.tokenizer, [tokens[pos].item()])[0] != q["read_token"]:
            raise ValueError(f"Invalid practice read position or token for {q['id']}")
        inputs.append((tensors, pos))
    addresses = [visit_address(model.config.text_config, i) for i in range(48)]
    h = capture(model, inputs, addresses, pilot=False)
    validate(h, len(rows))
    with NamedTemporaryFile(dir=cache.parent, delete=False) as tmp:
        save_file({"h": h}, tmp.name)
        Path(tmp.name).replace(cache)
    return ids, h
