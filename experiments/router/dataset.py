"""Small balanced task-routing dataset, independent of the lens benchmark."""
import random
from io import BytesIO

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image


def parquet(repo, revision, split):
    path = hf_hub_download(repo, f"plain_text/{split}-00000-of-00001.parquet",
                           repo_type="dataset", revision=revision)
    return pq.read_table(path)


def arithmetic(rng, test, i):
    a, b, c = rng.sample(range(2, 20), 3)
    words = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    x, y, z = (words[n] for n in (a, b, c))
    if test:
        return [
            f"What is {a} squared minus {b}?",
            f"A ticket costs {b} dollars. What is the cost for {a} adults and {c} children?",
            f"Double {x}, then subtract {y}. What remains?",
            f"Evaluate {a} + {b} * {c} =",
        ][i % 4]
    return [
        f"({a} + {b}) × {c} =",
        f"What is {a} times {b} plus {c}?",
        f"I had {a+b} apples, gave away {a} and bought {c}. How many are left?",
        f"Multiply {x} by {y} and add {z}.",
        f"Start at {a}. Add {b}. Triple the result. What do you get?",
        f"{a*b} / {b} + {c} =",
        f"What is the sum of {x}, {y} and {z}?",
        f"There are {a} boxes of {b} pencils. How many pencils are there?",
    ][i % 8]


def prepare(folder):
    rng = random.Random(42)
    photos = parquet("uoft-cs/cifar10", "0b2714987fa478483af9968de7c934580d0bb9a2", "test")
    labels = photos["label"].to_pylist()
    rows = []
    for test, split in enumerate(("train", "test")):
        qa = parquet("rajpurkar/squad", "7b6d24c440a36b6815f21b70d25016731768db1f",
                     "validation" if test else "train")
        questions = [q for q, answer in zip(qa["question"].to_pylist(), qa["answers"].to_pylist())
                     if 20 <= len(q) <= 160 and answer["text"][0].isalpha()]
        # Keep some digits in the semantic class.
        semantic = []
        for digits, count in ((True, 8), (False, 24)):
            semantic.extend(rng.sample(sorted({q for q in questions if any(map(str.isdigit, q)) == digits}), count))
        rng.shuffle(semantic)
        indices = rng.sample([i for i, label in enumerate(labels) if (label >= 8) == test], 32)
        prompts = (["Identify the subject.", "What is shown here?"] if test else
                   ["Name the object.", "Describe this.", "What is this?", "The subject is"])
        for i, index in enumerate(indices):
            image = Image.open(BytesIO(photos["img"][index].as_py()["bytes"]))
            image.convert("RGB").resize((160, 160)).save(folder / f"{index}.png")
            for label, prompt in (("visual", prompts[(i // 4) % len(prompts)]),
                                  ("numeric", arithmetic(rng, test, i)),
                                  ("semantic", semantic[i])):
                rows.append(dict(label=label, split=split, prompt=prompt,
                                 chat=bool((i // 2 + i // 8) % 2),
                                 image=f"{index}.png" if label == "visual" else None,
                                 patch=rng.randrange(25) if label == "visual" and i % 2 else None))
    return rows


def inputs(model, folder, row):
    from runner.lens import model_inputs

    prompt = row["prompt"]
    visual = row["image"] is not None
    token = model.processor.image_token if visual else ""
    if row["chat"]:
        prefix = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        if visual:
            prefix += f"<|message_user|><|content_image|>{token}<|end_message|>"
        text = prefix + f"<|message_user|><|content_text|>{prompt}<|end_message|><|message_model|>"
    else:
        text = token + prompt
    if not visual:
        return model_inputs(model, {"model_input": text}), -1
    image = Image.open(folder / row["image"]).convert("RGB")
    tensors = dict(model.processor(text=text, images=[image], return_tensors="pt"))
    if row["patch"] is None:
        return tensors, -1
    positions = (tensors["input_ids"][0] == model.processor.image_token_id).nonzero().flatten()
    # Keep the existing manifest and text cache. Use its draw as a seed,
    # since the processor determines the number of image tokens.
    rng = random.Random(f"{row['image']}:{row['patch']}")
    return tensors, positions[rng.randrange(len(positions))].item()


if __name__ == "__main__":
    import json
    from pathlib import Path

    folder = Path(__file__).parent / "data"
    folder.mkdir(exist_ok=True)
    rows = prepare(folder)
    (folder / "rows.json").write_text(json.dumps(rows, indent=2))
    print(len(rows), "prompts prepared in", folder)
