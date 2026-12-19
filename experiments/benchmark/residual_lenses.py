"""Training-free block residual readouts for Inkling 2 Mini."""
import torch


def _decode(model, mixed, dtype):
    hidden = model.model.language_model.norm(mixed.to(dtype))
    return model.lm_head(hidden.to(dtype)).float().topk(10).indices


def uniform_attn(model, h, block_states, layer):
    states = torch.cat((block_states, h[None])).float()
    normalized = states * torch.rsqrt(states.square().mean(-1, keepdim=True) + 1e-6)
    return _decode(model, normalized.mean(0), h.dtype)


def mean_residual_attn(model, h, block_states, layer):
    """Average one read per learned sublayer query, without repeating loop visits."""
    reads = []
    blocks, current = block_states[None, None], h[None, None]
    for index, decoder in enumerate(model.model.language_model.layers):
        blocks = blocks.to(decoder.device)
        current = current.to(decoder.device)
        # Layer zero has no attention_input. Full attention returns Q, K and V reads.
        if index:
            reads.extend(decoder.attention_input(blocks, current))
        reads.extend(decoder.mlp_input(blocks, current))
    mixed = torch.stack([read[0, 0].to(h.device) for read in reads]).mean(0)
    return _decode(model, mixed, h.dtype)
