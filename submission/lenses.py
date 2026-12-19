"""A token lens: a function the leaderboard calls on NDIF, once per layer visit it reads.

``submission.yaml`` names the function and the layer visits. The leaderboard runs the model
once per question. When those forward passes are over it wipes the prompts, and then calls the
function for each visit:

    lens(model: TransformersModel, h: torch.Tensor, block_states: torch.Tensor, layer: int) -> torch.Tensor

The model sets its state aside every six layers and starts the next block afresh, so a layer
visit is given two things. The lens gets both, at the question's read position only:

- ``h``: the running state of the current block as it enters the visit. A ``torch.Tensor`` of
  shape [hidden], which is [2304].
- ``block_states``: the states set aside by the blocks before it, oldest first. A
  ``torch.Tensor`` of shape [blocks, hidden]. The first is the read token's embedding. Visit 0
  has none and the last visits have four.

Both are ``torch.bfloat16``, carry no gradient, and are on the GPU of the layer they were read
at: the model is spread over several. ``layer`` is the visit's number, an ``int`` from 0 to 47.
``model`` is the model on NDIF, an ``nnsight.TransformersModel``: its modules can be called
(``model.lm_head(x)``), its weights cannot be read. The function is not given the prompt or any
other position.

The function returns token ids, best first: a ``torch.Tensor`` of integers, or a list of
``int``. The first ten are used.

Everything in this module executes on NDIF, so it can import only what NDIF has: the standard
library, torch, numpy, transformers and nnsight among others.
"""

from pathlib import Path

import torch
from nnsight import TransformersModel


REPOSITORY = "jadonm/inkling-mlp"
_weights = {}
_mlps = {}

# Read locally at import so NDIF receives the IDs with the lens.
_blocked_ids = tuple(map(int, Path(__file__).with_name("blocked_ids.txt").read_text().split()))
_blocked_by_device = {}


def mask_logits(logits):
    """Mask special tokens, invalid decodes and tokens without letters or numbers."""
    device = logits.device
    if device not in _blocked_by_device:
        _blocked_by_device[device] = torch.tensor(_blocked_ids, dtype=torch.long, device=device)
    return logits.index_fill(-1, _blocked_by_device[device], -torch.inf)


def make_mlp(residual=True):
    mlp = torch.nn.Sequential(
        torch.nn.Linear(2304, 512),
        torch.nn.GELU(),
        torch.nn.Linear(512, 2304),
    )
    if residual:
        torch.nn.init.zeros_(mlp[-1].weight)
        torch.nn.init.zeros_(mlp[-1].bias)
        # Older checkpoints have identical parameter shapes but no skip connection.
        mlp.register_buffer("residual", torch.tensor(True))
    return mlp


def corrected_state(mlp, x):
    """Apply the learned correction to Inkling's normalized state."""
    return x + mlp(x.float()).to(x.dtype)


def mlp_lens(model, h, block_states, layer):
    if not _weights:
        _weights.update(fetch(REPOSITORY, "mlp_lr4-3c5967d953ea.safetensors"))
    residual = "residual" in _weights
    x = model.model.language_model.norm(h) if residual else h
    if x.device not in _mlps:
        mlp = make_mlp(residual=residual)
        mlp.load_state_dict(_weights)
        _mlps[x.device] = mlp.to(device=x.device, dtype=torch.float32 if residual else x.dtype).requires_grad_(False)

    mlp = _mlps[x.device]
    state = corrected_state(mlp, x) if residual else mlp(x)
    return mask_logits(model.lm_head(state).float()).topk(10).indices


def logit_lens(model: TransformersModel, h: torch.Tensor, block_states: torch.Tensor, layer: int) -> torch.Tensor:
    """The model's own final norm and unembedding, applied early to the running state alone.
    No trained weights, and ``block_states`` is not used.

    The model itself first mixes the two, with ``model.model.language_model.final_input``. It
    also soft-caps its logits, which does not change their order, so that is left out.

    Args:
        model (nnsight.TransformersModel): The model on NDIF.
        h (torch.Tensor): The running state entering the layer visit, at the read position.
            Shape [2304], dtype torch.bfloat16.
        block_states (torch.Tensor): The states set aside by earlier blocks, at the same
            position. Shape [blocks, 2304] with 0 to 4 blocks, dtype torch.bfloat16.
        layer (int): The layer visit's number, 0 to 47.

    Returns:
        torch.Tensor: The ten likeliest token ids, best first. Shape [10], dtype torch.int64.
    """
    scores = model.lm_head(model.model.language_model.norm(h))  # [vocabulary]
    return mask_logits(scores.float()).topk(10).indices


def fetch(repository: str, filename: str, token: str | None = None) -> dict:
    """A lens's published weights, downloaded by NDIF itself: a dict of tensors on the CPU.

    The starter lens has no weights and does not call this. A lens that does publishes them to
    the Hugging Face Hub as a safetensors file. Its function calls this the first time it runs
    and keeps the result in a variable of this module, which lasts for one NDIF request, so the
    weights are fetched once per request and never travel in it. The file is read straight into
    memory and nothing is left on NDIF's disk. NDIF has no Hugging Face token of its own, so a
    private repository needs yours passed as ``token``: read it from the environment at the top
    of this module (``os.environ.get("HF_TOKEN")``), which runs on your side of the request.
    """
    import urllib.request

    import safetensors.torch

    request = urllib.request.Request(f"https://huggingface.co/{repository}/resolve/main/{filename}")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=600) as response:
        return safetensors.torch.load(response.read())
