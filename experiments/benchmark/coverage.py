"""Local readout ablations on the cached non-English language sweep."""
from collections import Counter

from experiments.benchmark.tuned import distinct_tokens


def eligible(text):
    return not (text.startswith("<|") and text.endswith("|>")) and any(c.isalnum() for c in text)


def decode(original, candidates, *, clean=True, fill=True, diversity=False,
           adjacent=()):
    """Candidates are (text, logit, special) in descending order."""
    seen = Counter()
    result = []
    for line, row in zip(original, candidates, strict=True):
        layer = line["layer"]
        size = 10 if fill else len(line["tokens"])
        numbers = [t for t in line["tokens"] if t.strip().isdecimal()]
        words = []
        extra = []
        for text, value, special in row:
            key = text.strip().lower()
            if clean and (special or not eligible(key)):
                continue
            if key.isdecimal():
                if layer in adjacent and value >= row[0][1] - 5:
                    extra.append(text)
                continue
            if diversity and value < row[0][1] - 1:
                value -= .5 * min(seen[key], 2)
            words.append((value, text))
        words.sort(key=lambda pair: -pair[0])
        tokens = distinct_tokens(numbers + distinct_tokens(extra)[:3] + [t for _, t in words])[:size]
        if len(tokens) != size:
            raise ValueError(f"Insufficient distinct candidates at visit {layer}")
        seen.update(t.strip().lower() for t in tokens)
        result.append(dict(layer=layer, tokens=tokens))
    return result


def variants(tokenizer, token, c, bias, base):
    special = set(tokenizer.all_special_ids)
    scores = c["values"] if bias is None else c["values"] + bias
    order = scores.argsort(descending=True, stable=True)
    ids = c["indices"].gather(-1, order)
    values = scores.gather(-1, order)

    def candidates(indices, logits):
        # Usually 64 suffice. Widen when numbers dominate the top ranks.
        for limit in (64, len(indices)):
            row = [(token(i), v, i in special)
                   for i, v in zip(indices[:limit].tolist(), logits[:limit].tolist())]
            keys = {t.strip().lower() for t, _, sp in row if not sp}
            if sum(eligible(k) and not k.isdecimal() for k in keys) >= 10:
                return row
        raise ValueError("Too few words in projection cache")

    rows = [[candidates(idx, val) for idx, val in zip(ii, vv)] for ii, vv in zip(ids, values)]
    if bias is None:
        yield "franken-coverage-clean-nolang", 0, lambda i: decode(base[i], rows[i])
        return

    for suffix, options in [
        ("special", dict(fill=False)),
        ("fill", dict(clean=False)),
        ("clean", {}),
        ("diverse", dict(diversity=True)),
        ("numeric-43", dict(adjacent=(43,))),
        ("numeric-45", dict(adjacent=(45,))),
        ("numeric-both", dict(adjacent=(43, 45))),
        ("diverse-numeric", dict(diversity=True, adjacent=(43, 45))),
    ]:
        def read(i, options=options):
            return decode(base[i], rows[i], **options)

        yield "franken-coverage-" + suffix, 1, read
