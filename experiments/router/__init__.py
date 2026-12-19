"""Named task classifiers for Inkling 2 Mini."""
from pathlib import Path

import torch
from safetensors.torch import load_file

CLASSES = ("visual", "numeric", "semantic")
ARTIFACTS = {"task-v1": Path(__file__).parent / "task-v1.safetensors"}


def load_classifier(classifier_id, device="cpu"):
    """Load once per device. Keep the probe parameters in float32."""
    return load_file(ARTIFACTS[classifier_id], device=str(device))


def classify(block_states, layer, weights):
    """For visits 43–47 return visual=0, numeric=1 or semantic=2, optionally batched."""
    if not 43 <= layer <= 47:
        raise ValueError("task-v1 requires visits 43–47")

    def scores(state, key):
        x = torch.nn.functional.normalize(state.float(), dim=-1)
        x = torch.nn.functional.normalize(x - weights[key + ".center"], dim=-1)
        return torch.nn.functional.linear(x, weights[key + ".weight"], weights[key + ".bias"])

    visual = scores(block_states[..., -1, :], "visual").argmax(-1) == 0
    text = scores(block_states[..., -2, :], "text")[..., 1:].argmax(-1) + 1
    return text.masked_fill(visual, 0)
