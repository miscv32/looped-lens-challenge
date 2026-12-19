import random

import nnsight
import torch
from safetensors.torch import save_file

from runner.lens import load_entry, model_inputs, visit_address
from submission import lenses
from submission.lenses import corrected_state, make_mlp, mask_logits


def soft_vote_loss(logits, options, temperature=1.0):
    """Logits are [visits, vocabulary]. The first option is the correct token ID."""
    logits = mask_logits(logits)
    other = logits.clone()
    other[:, options] = -torch.inf
    cutoff = other.topk(10).values[:, -1:]
    scores = torch.cat([logits[:, options], cutoff], dim=1)
    votes = (scores / temperature).softmax(dim=1).sum(dim=0)
    return torch.nn.functional.softplus(1.0 + votes[1:-1].max() - votes[0])


def train(singles, pairs, aux_weight=0.1):
    model = nnsight.TransformersModel("thinkingmachines/Inkling-2-Mini", task="image-text-to-text")
    _, visits = load_entry("submission/submission.yaml")
    addresses = [visit_address(model.config.text_config, visit) for visit in visits]

    # Each question has runner inputs, a correct token ID and a list of distractor IDs.
    groups = [[q] for q in singles] + list(pairs)
    random.shuffle(groups)
    batches = [
        [(model_inputs(model, q), q["read_position"], [q["correct"], *q["distractors"]])
         for q in group]
        for group in groups
    ]

    nnsight.register(lenses)
    with model.session(remote=True):
        with model.trace({"input_ids": torch.tensor([[1]]), "attention_mask": torch.ones(1, 1, dtype=torch.long)}):
            device = model.lm_head.inputs[0][0].device
        mlp = make_mlp().float().to(device)
        optimizer = torch.optim.AdamW(mlp.parameters(), lr=1e-3)
        for group in batches:
            optimizer.zero_grad()
            for inputs, position, options in group:
                with torch.no_grad():
                    with model.trace(inputs) as tracer:
                        states = []
                        for layer, run in addresses:
                            for _ in tracer.iter[run]:
                                h = model.model.language_model.layers[layer].inputs[0][0]
                                states.append(h[0, position].detach().to(device, copy=True))
                    x = model.model.language_model.norm(torch.stack(states)).detach()
                with torch.enable_grad():
                    logits = model.lm_head(corrected_state(mlp, x)).float()
                    loss = soft_vote_loss(logits, options)
                    if aux_weight:
                        targets = torch.full((len(logits),), options[0], dtype=torch.long, device=logits.device)
                        loss = loss + aux_weight * torch.nn.functional.cross_entropy(mask_logits(logits), targets)
                    # Accumulate both questions' gradients for a pair.
                    loss.backward()  # NDIF does not support the inputs argument.
            optimizer.step()
        weights = nnsight.save({k: v.cpu() for k, v in mlp.state_dict().items()})

    save_file(weights, "mlp_residual.safetensors")
