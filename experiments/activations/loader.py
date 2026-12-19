import json
from pathlib import Path

from safetensors.torch import load_file

DATA = Path(__file__).parent / "data" / "current"


def blocks(h, visit):
    """h contains all 48 visits for one question."""
    if not 0 <= visit < 48:
        raise IndexError(visit)
    start = 30 if visit >= 30 else 18 if visit >= 18 else 6
    indices = ([0] if visit else []) + list(range(start, visit, 6))
    return h[indices]


class Activations:
    def __init__(self):
        self.metadata = json.loads((DATA / "metadata.json").read_text())
        self.rows = {q: i for i, q in enumerate(self.metadata["ids"])}
        self.h = load_file(DATA / "h.safetensors")["h"]

    def get(self, question_id, visit):
        h = self.h[self.rows[question_id]]
        return h[visit], blocks(h, visit)
