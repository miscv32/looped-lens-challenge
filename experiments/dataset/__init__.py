"""Local training data and paired scoring for the Looped Lens Challenge."""
import os
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from datasets import DatasetDict, load_from_disk

ROOT = Path(__file__).resolve().parents[2] / '.leaderboard/training'


def load(split='train', *, seed=42):
    """Default to a balanced sample. Use 'full' for all training rows."""
    if split not in ('train', 'full', 'validation', 'original'):
        raise ValueError(split)
    os.environ['DATASET_PATH'] = str(ROOT / 'hf')  # both splits reuse the original images
    if split == 'original':
        return load_from_disk(ROOT / 'hf')
    data = load_from_disk(ROOT / 'expanded' / ('train' if split == 'full' else split))
    return balanced(data, seed=seed) if split == 'train' else data


def balanced(data, *, seed=42, per_category=3000, max_per_target=40):
    """Keep pairs intact and sample single questions without replacement."""
    rng = Random(seed)
    counts = Counter()
    selected = defaultdict(list)
    remaining = {}
    for name, subset in data.items():
        candidates = []
        for i, (word, pair) in enumerate(zip(subset['intermediate'], subset['pair_id'])):
            target = word.strip().casefold()
            if pair:
                selected[name].append(i)
                counts[target] += 1
            else:
                candidates.append((i, target))
        rng.shuffle(candidates)
        remaining[name] = candidates

    # Alternate categories so shared labels cannot exhaust their budget in one subset.
    for _ in range(per_category):
        for name, candidates in remaining.items():
            if len(selected[name]) >= per_category:
                continue
            while candidates:
                i, target = candidates.pop()
                if counts[target] < max_per_target:
                    selected[name].append(i)
                    counts[target] += 1
                    break
    return DatasetDict({name: subset.select(selected[name]) for name, subset in data.items()})


def groups(split):
    pairs = defaultdict(list)
    for q in split:
        if q['pair_id']:
            pairs[q['pair_id']].append(q)
        else:
            yield [q]
    for key, pair in pairs.items():
        if len(pair) != 2 or pair[0]['correct'] == pair[1]['correct']:
            raise ValueError(f'Invalid role pair {key}')
        yield pair


def training_inputs(data):
    singles, pairs = [], []
    for split in data.values():
        for group in groups(split):
            if len(group) == 1:
                singles.append(group[0])
            else:
                pairs.append(group)
    return singles, pairs


def score(data, passed):
    """Return each subset's contribution given a mapping of question ID to pass/fail."""
    scores = {}
    for name, split in data.items():
        results = [all(passed[q['id']] for q in group) for group in groups(split)]
        scores[name] = 0.2 * (sum(results) / len(results))
    return scores
