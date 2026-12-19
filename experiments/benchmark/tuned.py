"""Apply the saved affine maps locally and decode on NDIF."""
import hashlib
import json


def load_training(folder):
    from safetensors.torch import load_file
    import torch

    data = json.loads((folder / "run.json").read_text())
    visits = data["args"]["visits"]
    if (data["args"]["name"] != folder.name or not 1 <= len(visits) <= 10
            or any(type(v) is not int or not 0 <= v < 48 for v in visits)
            or visits != sorted(set(visits))):
        raise ValueError(f"Invalid training metadata in {folder}")
    path = folder / "lens.safetensors"
    weights = load_file(path)
    for v in visits:
        for key, shape in (("weight", (2304, 2304)), ("bias", (2304,))):
            tensor = weights.get(f"{v}.{key}")
            if (tensor is None or tensor.shape != shape or tensor.dtype != torch.float32
                    or not torch.isfinite(tensor).all()):
                raise ValueError(f"Invalid {v}.{key} in {path}")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return data, weights, digest


def translate(h, visits, weights):
    import torch

    return torch.stack([
        torch.nn.functional.linear(h[:, v].float(), weights[f"{v}.weight"],
                                   weights[f"{v}.bias"]).to(h.dtype)
        for v in visits
    ], dim=1)


def distinct_tokens(tokens):
    """Keep the highest-ranked original spelling of each normalized token."""
    seen = set()
    result = []
    for token in tokens:
        key = token.strip().lower()
        if key and key not in seen:
            seen.add(key)
            result.append(token)
            if len(result) == 10:
                break
    return result


def decode(model, states, k=10, *, softcap=True, baseline=None, alpha=0.0, keep=None, bias=None):
    import nnsight
    import torch

    with model.session(remote=True):
        with torch.no_grad():
            norm = model.model.language_model.norm
            x = states.flatten(0, 1).to(norm.device)
            logits = model.lm_head(norm(x)).float()
            if softcap:
                logits = model.logit_softcap(logits)
            if baseline is not None:
                logits = logits - alpha * baseline.to(logits.device, dtype=logits.dtype)
            if bias is not None:
                logits.add_(bias.to(logits.device))
            if keep is not None:
                logits.masked_fill_(~keep.to(logits.device), -torch.inf)
            ids = logits.topk(k).indices.reshape(states.shape[0], states.shape[1], k)
            result = nnsight.save(ids.cpu())
    return result

def calibrated_decode(model, states, baselines, alpha):
    """Send one FP16 vocabulary vector per request to stay below the NDIF limit."""
    import torch

    columns = []
    for column, baseline in zip(states.unbind(1), baselines, strict=True):
        batches = [decode(model, chunk.clone(), k=30, baseline=baseline.half(), alpha=alpha)
                   for chunk in column.unsqueeze(1).split(96)]
        columns.append(torch.cat(batches))
    return torch.cat(columns, dim=1)
