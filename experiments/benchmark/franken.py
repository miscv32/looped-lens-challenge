"""Combine plain J++ with two numeric reads at visit 44."""

from itertools import zip_longest

from experiments.benchmark.tuned import distinct_tokens

NAME = "franken-lens"


def vocabulary(tokenizer, size):
    import torch

    # Encode both masks in one byte per token for the NDIF request.
    codes = torch.zeros(size, dtype=torch.uint8)
    for i in range(min(len(tokenizer), size)):
        text = tokenizer.decode([i]).strip()
        codes[i] = 2 if text.isdecimal() else int(any(c.isalnum() for c in text))
    return codes


def decode(model, states, raw44, codes, *, candidates=0):
    import nnsight
    import torch

    # One projection for the five J++ states and the unmodified state.
    inputs = torch.cat((states, raw44[:, None]), dim=1)
    with model.session(remote=True):
        with torch.no_grad():
            norm = model.model.language_model.norm
            x = inputs.flatten(0, 1).to(norm.device)
            scores = model.lm_head(norm(x)).float().reshape(inputs.shape[0], 6, -1)
            raw = scores[:, 5].topk(30).indices
            logits = model.logit_softcap(scores[:, :5])
            flags = codes.to(logits.device)
            logits.masked_fill_(flags == 0, -torch.inf)
            numeric = flags == 2
            at44 = logits[:, 1]
            mass = (at44.softmax(-1) * numeric).sum(-1, keepdim=True)
            boost = 5 * torch.sigmoid((mass - 0.02) / 0.005)
            boosted = (at44 + boost * numeric).topk(30).indices
            ids = torch.cat((logits.topk(30).indices, raw[:, None], boosted[:, None]), dim=1)
            if candidates:
                values, indices = logits.topk(candidates)
                result = nnsight.save((ids.cpu(), indices.int().cpu(), values.cpu()))
            else:
                result = nnsight.save(ids.cpu())
    return result


def combine(rows):
    plain = rows[:5]
    raw, boosted = rows[5:]
    numeric = any(t.strip().isdecimal() for t in raw)
    result = []
    for layer, tokens in enumerate(plain, 43):
        words = [t for t in tokens if not t.strip().isdecimal()]
        if layer == 44 and numeric:
            numbers = [t for pair in zip_longest(raw, boosted, fillvalue="") for t in pair if t.strip().isdecimal()]
            words = distinct_tokens(numbers + words)
        result.append(dict(layer=layer, tokens=words or tokens[:1]))
    return result
