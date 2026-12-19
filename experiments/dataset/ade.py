"""Pick a single well-labelled Inkling patch from each ADE20K photograph."""
from collections import Counter
from io import BytesIO
from random import Random

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

REV = "bbf21e2662a83fa741b7daac9cfd5a074b1b1056"
OBJECTS = ("wall floor ceiling door window chair table bed sofa desk lamp cabinet shelf mirror "
           "clock sink toilet pillow curtain rug fence bridge tower building road car "
           "bus truck boat person tree flower plant grass mountain rock sky water sand snow").split()
COLORS = "red orange yellow green blue purple brown white gray black".split()
MATERIALS = "wood glass metal fabric tile stone brick concrete plastic".split()
PROMPTS = {
    "object": ["Identify the object or surface in this patch.", "What does this area show?",
               "Name what occupies the marked grid cell."],
    "color": ["What color dominates this patch?", "Name the main hue in this cell.",
              "Which color covers most of this region?"],
    "material": ["What material is visible here?", "What is this part made of?",
                 "Identify the material in this region."],
    "brightness": ["Is this patch bright or dark?", "Classify the light level here as bright or dark."],
}


def color(patch):
    # Require a consensus of pixels away from hue boundaries.
    hsv = np.asarray(Image.fromarray(patch).convert("HSV"))
    h, s, v = hsv.transpose(2, 0, 1)
    for name, mask in [('black', v < 46), ('white', (s < 29) & (v > 211)),
                       ('gray', (s < 26) & (v > 66) & (v < 185))]:
        if mask.mean() > .78:
            return name
    vivid = (s > 86) & (v > 85)
    for name, low, high in [('red', -1, 7), ('red', 247, 256), ('orange', 10, 26),
                            ('yellow', 31, 48), ('green', 51, 111), ('blue', 137, 177),
                            ('purple', 185, 211)]:
        if (vivid & (h > low) & (h < high)).mean() > .72:
            if name in ('orange', 'red', 'yellow') and np.median(v) < 170:
                return 'brown' if name == 'orange' else None
            return name


def examples(directory, image_token, chat):
    rng = Random(42)
    counts = Counter()
    quota = dict(object=100, color=50, material=24, brightness=26)
    (directory / 'images').mkdir(parents=True, exist_ok=True)
    for shard in [0, 4, 8]:
        limit = {0: .35, 4: .67, 8: 1}[shard]
        goals = {kind: round(n*limit) for kind,n in quota.items()}
        path = hf_hub_download('1aurent/ADE20K', f'data/train-{shard:05}-of-00010.parquet',
                               repo_type='dataset', revision=REV)
        columns = ['filename', 'image', 'segmentations', 'objects.list.element.name_ndx',
                   'objects.list.element.name', 'objects.list.element.parts.part_level',
                   'objects.list.element.attributes']
        for batch in pq.ParquetFile(path).iter_batches(16, columns=columns):
            for row in batch.to_pylist():
                if all(counts[f] >= n for f,n in goals.items() if f != 'material'):
                    if not any(o['attributes'] in MATERIALS for o in row['objects']):
                        continue
                photo = Image.open(BytesIO(row['image']['bytes'])).convert('RGB')
                w, h = [max(1, round(8 * d / max(photo.size))) for d in photo.size]
                photo = photo.resize((40*w, 40*h), Image.Resampling.LANCZOS)
                seg = Image.open(BytesIO(row['segmentations'][0]['bytes']))
                seg = np.asarray(seg.resize(photo.size, Image.Resampling.NEAREST), dtype=int)
                labels = (seg[:,:,0] // 10) * 256 + seg[:,:,1]
                candidates = []
                for k in rng.sample(range(w*h), w*h):
                    y, x = divmod(k, w)
                    box = np.s_[40*y:40*y+40, 40*x:40*x+40]
                    region = labels[box]
                    label = region[20,20]
                    if not label or (region == label).mean() < .85:
                        continue
                    objects = [o for o in row['objects'] if o['name_ndx'] == label
                               and o['parts']['part_level'] == 0]
                    if not objects:
                        continue
                    name = next((s for s in objects[0]['name'].split(', ') if s in OBJECTS), None)
                    attrs = {o['attributes'] for o in objects}
                    if len(attrs) == 1 and next(iter(attrs)) in MATERIALS:
                        candidates.append(('material', attrs.pop(), k, MATERIALS))
                    if name:
                        candidates.append(('object', name, k, OBJECTS))
                    rgb = np.asarray(photo)[box]
                    hue = color(rgb)
                    if hue:
                        candidates.append(('color', hue, k, COLORS))
                    lum = rgb @ [.299, .587, .114]
                    if (lum < 65).mean() > .85 or (lum > 195).mean() > .85:
                        candidates.append(('brightness', 'bright' if lum.mean() > 128 else 'dark',
                                           k, ['bright','dark']))
                # Distribute examples across shards, and prefer underrepresented labels.
                choices = [c for c in candidates if counts[c[0]] < goals[c[0]]
                           and counts[c[:2]] < dict(object=6, color=9, material=12, brightness=13)[c[0]]]
                if not choices:
                    continue
                kind, gold, k, pool = min(choices, key=lambda c: counts[c[:2]] / quota[c[0]])
                counts[kind] += 1
                counts[kind, gold] += 1
                stem = row['filename'].split('.')[0]
                file = f'images/{stem}.png'
                photo.save(directory / file)
                y, x = divmod(k, w)
                prompt = f'Row {y+1}, column {x+1} of a {h} by {w} grid, counting from top left. '
                prompt += rng.choice(PROMPTS[kind])
                text = chat([dict(type='text', text=prompt), dict(type='image')])
                text = text.replace(image_token, image_token * (w*h))
                yield dict(id=stem, family='patch_'+kind, model_input=text, images=[file],
                           patch=k, intermediate=gold, alternatives=rng.sample(
                               [s for s in pool if s != gold], min(4, len(pool)-1)))
                if all(counts[f] >= n for f,n in goals.items()):
                    break
            if all(counts[f] >= n for f,n in goals.items()):
                break
    if any(counts[f] != n for f,n in quota.items()):
        raise ValueError(counts)
