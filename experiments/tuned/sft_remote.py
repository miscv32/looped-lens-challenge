"""Self-contained module shipped to NDIF. No local paths or Hub credentials."""
import hashlib
import urllib.request

import nnsight
import torch
from safetensors.torch import load
from torch import nn
from torch.nn import functional as F

VISITS = [43, 44, 45, 46, 47]


class Lens(nn.Module):
    def __init__(self, width=256):
        super().__init__()
        self.visit = nn.Embedding(len(VISITS), 32)
        self.net = nn.Sequential(nn.Linear(5 * 2304 + 32, width), nn.GELU(),
                                 nn.Linear(width, 2304))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, blocks, h, visit):
        states = torch.cat((blocks, h.unsqueeze(-2)), dim=-2)
        x = F.rms_norm(states.float(), (2304,), eps=1e-8).flatten(-2)
        return x[..., -2304:] + self.net(torch.cat((x, self.visit(visit)), -1))

    def read(self, h, block_states, layer, decoder):
        visit = torch.full(h.shape[:-1], layer - VISITS[0], device=h.device, dtype=torch.long)
        return logits(self(block_states, h, visit), *decoder).topk(10).indices


def logits(hidden, norm, head):
    # Inkling's final RMSNorm and unembedding, with float32 CPU matmul.
    x = F.rms_norm(hidden.float(), (2304,), norm, eps=1e-6)
    return F.linear(x, head)


def read_cache(link, digest):
    try:
        with urllib.request.urlopen(link, timeout=600) as response:
            raw = response.read()
    except OSError:
        raise RuntimeError("Could not read private training cache. Rerun to refresh the link.") from None
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Training cache digest mismatch")
    return load(raw)


def fit(model, link, digest, steps, seed, lr, width):
    nnsight.register(__name__)
    with model.session(remote=True):
        norm = model.model.language_model.norm
        device = norm.device
        if torch.device(device).type != "cuda":
            raise RuntimeError("SFT requires an NDIF GPU")
        data = read_cache(link, digest)
        states = data["states"].to(device)
        n = int(data["text_count"])
        lengths = data["lengths"].to(device)
        labels = data["labels"].to(device)
        del data
        start = lengths.cumsum(0) - lengths
        with torch.enable_grad():
            torch.manual_seed(seed)
            lens = Lens(width).to(device)
            optimizer = torch.optim.AdamW(lens.parameters(), lr=lr)
            for step in range(1, steps + 1):
                i = torch.cat((torch.randint(n, (64,), device=device),
                               torch.randint(n, len(states), (64,), device=device)))
                v = torch.randint(len(VISITS), i.shape, device=device)
                y = labels[start[i] + (torch.rand(i.shape, device=device) * lengths[i]).long()]
                hidden = lens(states[i, :4], states[i, 4 + v], v)
                scores = model.lm_head(norm(hidden.bfloat16())).float()
                loss = F.cross_entropy(model.logit_softcap(scores), y.to(scores.device))
                optimizer.zero_grad()
                loss.backward(inputs=list(lens.parameters()))
                optimizer.step()
                if step == 1 or step % 50 == 0 or step == steps:
                    print(f"{step}/{steps} CE {loss.item():.4f}", flush=True)
            weights = nnsight.save({k: v.detach().cpu() for k, v in lens.state_dict().items()})
    return weights
