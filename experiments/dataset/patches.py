"""Build patch questions from the three cached ADE20K training shards."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from hashlib import sha256
from io import BytesIO
from random import Random

import numpy as np
import pyarrow.parquet as pq
from datasets import Dataset, load_from_disk
from huggingface_hub import hf_hub_download
from PIL import Image

from . import ROOT
from .ade import COLORS, MATERIALS, REV, color

PROMPTS = {
    'object': 'Name the object or surface in each image patch in one word.',
    'material': 'Name the visible material in each image patch in one word.',
    'color': 'Name the dominant color of each image patch in one word.',
    'brightness': 'Classify each image patch as bright or dark.',
}
DIRECTORY = ROOT / 'hf' / 'patches'


def photos():
    columns = ['filename', 'image', 'segmentations', 'objects.list.element.name_ndx',
               'objects.list.element.name', 'objects.list.element.parts.part_level',
               'objects.list.element.attributes']
    for shard in (0, 4, 8):
        path = hf_hub_download('1aurent/ADE20K', f'data/train-{shard:05}-of-00010.parquet',
                               repo_type='dataset', revision=REV, local_files_only=True)
        for batch in pq.ParquetFile(path).iter_batches(16, columns=columns):
            yield from batch.to_pylist()


def extract(row):
    stem = row['filename'].split('.')[0]
    photo = Image.open(BytesIO(row['image']['bytes'])).convert('RGB')
    w, h = [max(1, round(10 * d / max(photo.size))) for d in photo.size]
    photo = photo.resize((40*w, 40*h), Image.Resampling.LANCZOS)
    rgb = np.asarray(photo)
    seg = Image.open(BytesIO(row['segmentations'][0]['bytes']))
    seg = np.asarray(seg.resize(photo.size, Image.Resampling.NEAREST), dtype=np.int32)
    labels = (seg[:, :, 0] // 10) * 256 + seg[:, :, 1]
    grid = labels.reshape(h, 40, w, 40).transpose(0, 2, 1, 3)
    center = grid[:, :, 20, 20]
    coverage = (grid == center[:, :, None, None]).mean(axis=(2, 3))

    names, materials = {}, defaultdict(set)
    for obj in row['objects']:
        if obj['parts']['part_level'] == 0:
            label = obj['name_ndx']
            names[label] = obj['name']
            materials[label].add(obj['attributes'])

    # Use the clearest cell per label. Inkling flattens the image in row-major order.
    found = {}
    for k in np.argsort(-coverage.ravel(), kind='stable'):
        y, x = divmod(int(k), w)
        if coverage[y, x] < .85:
            break
        label = center[y, x]
        if label not in names:
            continue
        found.setdefault(('object', names[label]), int(k))
        attrs = materials[label]
        if len(attrs) == 1 and next(iter(attrs)) in MATERIALS:
            found.setdefault(('material', next(iter(attrs))), int(k))
        patch = rgb[40*y:40*y+40, 40*x:40*x+40]
        hue = color(patch)
        if hue:
            found.setdefault(('color', hue), int(k))
        luminance = patch @ [.299, .587, .114]
        if (luminance < 65).mean() > .85:
            found.setdefault(('brightness', 'dark'), int(k))
        elif (luminance > 195).mean() > .85:
            found.setdefault(('brightness', 'bright'), int(k))
    if found:
        photo.save(DIRECTORY / f'{stem}.png', compress_level=1)
    return stem, w*h, found


def build():
    DIRECTORY.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as workers:
        items = list(workers.map(extract, photos(), chunksize=8))

    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained('thinkingmachines/Inkling-2-Mini', local_files_only=True)
    tok = processor.tokenizer
    image = processor.image_token
    blocked = set(map(int, (ROOT.parents[1] / 'submission/blocked_ids.txt').read_text().split()))

    @cache
    def variants(word):
        result = []
        for form in (word, word.capitalize(), word.upper()):
            for prefix in (' ', ''):
                ids = tok.encode(prefix + form, add_special_tokens=False)
                if len(ids) == 1 and ids[0] not in blocked and ids[0] not in result:
                    result.append(ids[0])
        return result

    @cache
    def prompt(kind, size):
        content = [dict(type='text', text=PROMPTS[kind]), dict(type='image')]
        text = tok.apply_chat_template([dict(role='user', content=content)], tokenize=False,
                                       reasoning_effort='none', add_generation_prompt=True)
        text = text.replace(image, image * size)
        ids = tok.encode(text, add_special_tokens=False)
        return text, ids.index(tok.convert_tokens_to_ids(image))

    # Keep the original 200 photos on their existing sides of the split.
    old = list(load_from_disk(ROOT / 'hf' / 'image')['id'])
    Random(42).shuffle(old)
    original = {stem: i < 20 for i, stem in enumerate(old)}

    def validation(stem):
        return original.get(stem, int(sha256(stem.encode()).hexdigest(), 16) % 10 == 0)

    @cache
    def object_word(name):
        return next((s for s in name.split(', ') if s.isalpha() and variants(s)), None)

    counts = Counter(object_word(name) for stem, _, found in items if not validation(stem)
                     for kind, name in found if kind == 'object')
    pools = dict(object=sorted(s for s, n in counts.items() if s and n >= 3),
                 color=COLORS, brightness=['bright', 'dark'], material=MATERIALS)
    print(len(pools['object']), 'object labels', flush=True)
    rng = Random(42)
    rows = defaultdict(list)
    for stem, size, found in items:
        split = 'validation' if validation(stem) else 'train'
        used = set()
        for (kind, label), patch in found.items():
            word = object_word(label) if kind == 'object' else label
            if word not in pools[kind] or (kind, word) in used:
                continue
            used.add((kind, word))
            text, start = prompt(kind, size)
            other = [s for s in pools[kind] if s != word]
            distractors = [variants(s)[0] for s in rng.sample(other, min(4, len(other)))]
            correct = variants(word)
            rows[split].append(dict(
                id=f'{stem}-{kind}-{patch}', family='patch_'+kind, source='ADE20K',
                language='en', model_input=text, images=[f'patches/{stem}.png'],
                read_position=start + patch, read_token=image, pair_id=None,
                intermediate=word, correct=correct[0], correct_ids=correct,
                distractors=distractors, answer=None, trace=None, target_step=None))

    for split, questions in rows.items():
        print(split, len(questions), len({q['images'][0] for q in questions}),
              Counter(q['family'] for q in questions), flush=True)
        Dataset.from_list(questions).save_to_disk(ROOT / 'expanded' / split / 'image')


if __name__ == '__main__':
    build()
