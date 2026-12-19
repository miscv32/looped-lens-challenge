"""When does a two-hop calculation resemble a direct calculation of each result?"""
import random
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file

ROOT = Path(__file__).parent / "output" / ".timing"


def expressions(reverse=False):
    # Distinct operands in reference and test prompts. Each label appears with
    # every value of the other label. Neither answer is written in the input.
    rng = random.Random(97)
    for base in (30, 80):
        for i in range(base, base+10):
            for a in (11, 14, 17, 19):
                yield f"{i+a} - {a}"
    if reverse:
        for i in range(80, 90):
            for y in range(30, 40):
                a = rng.randint(21, 29)
                yield f"({a} + {i-a}) - {i-y}"
        return
    for i in range(30, 40):
        for y in range(80, 90):
            a = rng.randint(150, 169)
            yield f"({a} - {a-i}) + {y-i}"


def collect(reverse=False):
    import nnsight
    from experiments.activations.collect import capture, validate, MODEL
    from runner.lens import model_inputs, visit_address
    model = nnsight.TransformersModel(MODEL, task="image-text-to-text")
    addresses = [visit_address(model.config.text_config, i) for i in range(48)]
    ROOT.mkdir(exist_ok=True)
    items = list(expressions(reverse))
    for start in range(0, len(items), 30):
        path = ROOT / filename(start, reverse)
        if path.exists():
            continue
        inputs = []
        for expr in items[start:start+30]:
            prompt = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                      f"<|message_user|><|content_text|>Compute {expr}. Reply with only the final number, "
                      "nothing else.<|end_message|><|message_model|><|content_text|>")
            tensors = model_inputs(model, dict(model_input=prompt))
            inputs.append((tensors, tensors["input_ids"].shape[1]-1))
        h = capture(model, inputs, addresses, False)
        validate(h, len(inputs))
        save_file({"h": h}, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print(start+len(inputs), flush=True)


def centered(x):
    return torch.nn.functional.normalize(x - x.mean(0), dim=-1)


def compare(h, reverse=False):
    # Center within each template. Exclude constant states from forced-choice accuracy.
    test = centered(h[80:])
    for j, label in enumerate(("intermediate", "final")):
        targets = torch.arange(100) // 10 if j == 0 else torch.arange(100) % 10
        k = 1-j if reverse else j
        anchors = h[k*40:(k+1)*40].reshape(10, 4, 48, -1).mean(1)
        sim = torch.einsum("bvd,kvd->bvk", test, centered(anchors))
        tied = sim == sim.max(2, keepdim=True).values
        accuracy = (tied.float() / tied.sum(2, keepdim=True))[torch.arange(100), :, targets].mean(0)
        print(label, " ".join(f"{v}={x:.0%}" for v, x in enumerate(accuracy)))


def filename(start, reverse):
    return ("reverse-" if reverse and start >= 60 else "") + f"{start}.safetensors"


def decode_grid(h, reverse):
    import nnsight
    from experiments.benchmark.tuned import decode
    from experiments.tuned.run import MODEL
    from runner.lens import token_strings

    model = nnsight.TransformersModel(MODEL, task="image-text-to-text")
    visits = [6, 12, 16, 17, 23, 29, 30, 32, 33, 34, 35, 36, 38, 40, 41, 42, 43, 44, 45, 47]
    # Two visits per request. Cache raw top tens so this test can be repeated offline.
    for start in range(0, len(visits), 2):
        pair = visits[start:start+2]
        path = ROOT / f"top-{reverse}-{pair[0]}-{pair[1]}.safetensors"
        if not path.exists():
            top = decode(model, h[80:, pair].clone(), 10, softcap=False)
            save_file({"top": top}, path)
        top = load_file(path)["top"]
        for v, column in zip(pair, top.unbind(1)):
            mid = final = 0
            for i, row in enumerate(column):
                words = {t.strip() for t in token_strings(model.tokenizer, row.tolist())}
                mid += str((80 if reverse else 30) + i//10) in words
                final += str((30 if reverse else 80) + i%10) in words
            print(f"visit {v} intermediate {mid} final {final}", flush=True)


if __name__ == "__main__":
    for reverse in (False, True):
        collect(reverse)
        h = torch.cat([load_file(ROOT / filename(i, reverse))["h"] for i in range(0, 180, 30)])
        compare(h.float(), reverse)
        decode_grid(h, reverse)
