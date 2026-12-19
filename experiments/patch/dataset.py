"""Align ADE20K instance annotations with Inkling's row-major 40 px patches."""
import random
from io import BytesIO

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

REVISION = "bbf21e2662a83fa741b7daac9cfd5a074b1b1056"
SIDE = 160
PATCHES = 16
COLOURS = "black gray white red orange yellow green cyan blue purple pink brown".split()
ATTRIBUTES = set(("wood wooden metal glass plastic fabric leather stone concrete brick marble tile "
                  "carpet translucent opaque open closed sitting standing hanging sliding painted").split())


def tiles(array):
    return array.reshape(4, 40, 4, 40, -1).transpose(0, 2, 1, 3, 4).reshape(PATCHES, 1600, -1)


def colour_bins(image):
    hsv = tiles(np.asarray(image.convert("HSV"))).astype(float)
    h, s, v = hsv.transpose(2, 0, 1)
    hue = np.digitize(h * 360 / 255, [15, 42, 68, 165, 195, 255, 295, 345])
    colour = np.array([3, 4, 5, 6, 7, 8, 9, 10, 3])[hue]
    colour[(hue == 1) & (v < 160)] = 11
    colour[s < 42] = 1
    colour[(s < 42) & (v > 212)] = 2
    colour[v < 48] = 0
    return colour


def appearance(image):
    colour = colour_bins(image)
    gray = tiles(np.asarray(image.convert("L"))).astype(float).reshape(-1, 40, 40)
    edge = sum(abs(np.diff(gray, axis=ax)).mean((1, 2)) for ax in (1, 2)) / 2
    for pixels, light, contrast in zip(colour, gray.mean((1, 2)), edge):
        counts = np.bincount(pixels)
        colours = [COLOURS[i] for i in counts.argsort()[::-1][:2] if counts[i] >= 320]
        attrs = ["dark"] if light < 80 else ["bright"] if light > 175 else []
        if contrast < 4:
            attrs.append("smooth")
        elif contrast > 15:
            attrs.append("textured")
        yield colours, attrs


def annotate(row):
    image = Image.open(BytesIO(row["image"]["bytes"])).convert("RGB").resize((SIDE, SIDE))
    mask = Image.open(BytesIO(row["segmentations"][0]["bytes"])).convert("RGB")
    mask = tiles(np.asarray(mask.resize(image.size, Image.Resampling.NEAREST))).astype(int)
    classes = mask[..., 0] // 10 * 256 + mask[..., 1]
    objects = [o for o in row["objects"] if o["parts"]["part_level"] == 0]
    # Blue encodes the instance index scaled to 255. Require class agreement
    # before attributing an instance property, including on crowded scenes.
    instances = np.rint(mask[..., 2] * len(objects) / 255).astype(int)
    by_id = {o["id"] + 1: o for o in objects}
    names = {o["name_ndx"]: o["name"].lower().split(", ") for o in objects}
    labels = []
    for ids, inst, (colours, attrs) in zip(classes, instances, appearance(image)):
        counts = np.bincount(ids)
        words = []
        for idx in counts.argsort()[::-1][:3]:
            if idx not in names or counts[idx] < 240:
                continue
            words.append(names[idx])
            number = np.bincount(inst[ids == idx]).argmax()
            obj = by_id.get(number)
            if obj and obj["name_ndx"] == idx and len(objects) <= 255:
                attrs.extend(sorted(ATTRIBUTES.intersection(obj["attributes"].lower().split(","))))
        labels.append((words, colours, attrs))
    return image, labels


def examples():
    rng = random.Random(42)
    for shard in (0, 4, 8):
        path = hf_hub_download("1aurent/ADE20K", f"data/train-{shard:05}-of-00010.parquet",
                               repo_type="dataset", revision=REVISION)
        file = pq.ParquetFile(path)
        chosen = set(rng.sample(range(file.metadata.num_rows), 512))
        offset = 0
        for batch in file.iter_batches(64, columns=["image", "segmentations", "objects", "filename"]):
            for i in range(len(batch)):
                if offset + i in chosen:
                    row = batch.slice(i, 1).to_pylist()[0]
                    yield row["filename"], *annotate(row)
            offset += len(batch)
