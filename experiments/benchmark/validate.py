"""Check the cached inputs and every output before running score_eval."""
import hashlib
import json
from pathlib import Path

import yaml

from experiments.activations.loader import DATA
from experiments.dataset.build_eval import SIZE

HERE = Path(__file__).resolve().parent

PUBLIC = HERE.parent / "dataset/generated/evaluation/public/questions.jsonl"


def check_inputs():
    metadata = json.loads((DATA / "metadata.json").read_text())
    with (DATA / "h.safetensors").open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == metadata["sha256"]
    raw = PUBLIC.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == metadata["dataset_sha256"]
    ids = [json.loads(line)["id"] for line in raw.splitlines()]
    assert ids == metadata["ids"] and len(set(ids)) == len(ids) == SIZE
    return ids


def benchmark_rows(ids):
    """Preserve the row indices into the full activation cache."""
    return [i for i, uid in enumerate(ids) if not uid.startswith("paired_geography-")]


def validate(path, ids, visits):
    with path.open() as file:
        for uid, line in zip(ids, file, strict=True):
            obj = json.loads(line)
            assert obj["id"] == uid
            assert [r["layer"] for r in obj["readouts"]] == visits
            for r in obj["readouts"]:
                assert len(r["tokens"]) <= 10 and all(isinstance(t, str) for t in r["tokens"])
    print(f"Verified {len(ids)} questions, {len(ids)*len(visits)} readouts")


if __name__ == "__main__":
    visits = yaml.safe_load((HERE.parents[1] / "submission/submission.yaml").read_text())["layers"]
    validate(HERE / "output/readouts.jsonl", check_inputs(), visits)
