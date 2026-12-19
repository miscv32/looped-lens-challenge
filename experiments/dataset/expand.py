"""Combine the existing local dataset with published Inkling questions."""
import json
from collections import defaultdict
from functools import cache
from random import Random

from datasets import Dataset, DatasetDict, load_from_disk
from transformers import AutoTokenizer

from . import ROOT, groups

# The two patterns select published training and validation files respectively.
BANKS = {
    'public-bridges-bravo': ('data/train/*.jsonl', 'data/eval/*.val.jsonl'),
    'dfamilies-echo': ('checked/train/*.jsonl', 'checked/eval/*.val.jsonl'),
    'golf': ('data/*/train.jsonl', 'data/*/val.jsonl'),
    'restart-families': ('train/*.jsonl', 'eval/*.val.jsonl'),
}


def subset(family):
    if family.startswith(('math_', 'wsbfull_arith', 'wsbfull_chain')):
        return 'arithmetic'
    if family.startswith(('hop_', 'cf_two', 'rel_two', 'mq_', 'wsbfull_model_mh',
                          'wsbfull_multihop', 'twohop', 'chain_capital', 'htl_bridge')):
        return 'multihop'
    return 'semantic'


def prompt_key(text):
    # Ignore the assistant prefix when comparing chat prompts with plain versions.
    body = text.partition('<|message_user|>')[2] or text
    body = body.removeprefix('<|content_text|>').partition('<|end_message|>')[0]
    return ' '.join(body.casefold().split())


def read(path):
    with path.open() as f:
        yield from map(json.loads, f)


def build():
    tok = AutoTokenizer.from_pretrained('thinkingmachines/Inkling-2-Mini', local_files_only=True)
    blocked = set(map(int, (ROOT.parents[1] / 'submission/blocked_ids.txt').read_text().split()))
    rng = Random(42)

    @cache
    def variants(word):
        result = []
        for form in dict.fromkeys([word, word.lower(), word.capitalize(), word.upper()]):
            for prefix in ([''] if word.isdecimal() else [' ', '']):
                ids = tok.encode(prefix + form, add_special_tokens=False)
                if len(ids) == 1 and ids[0] not in blocked and ids[0] not in result:
                    if tok.decode(ids).strip().casefold() == word.casefold():
                        result.append(ids[0])
        return result

    base = load_from_disk(ROOT / 'hf')
    practice = ROOT.parent / 'data/practice/private/questions.jsonl'
    seen = {prompt_key(q['model_input']) for q in read(practice)} if practice.exists() else set()
    images = list(base['image'])
    rng.shuffle(images)
    for split in ('validation', 'train'):
        rows = defaultdict(list)
        for q in (images[:20] if split == 'validation' else images[20:]):
            rows['image'].append(dict(q, source='local', correct_ids=variants(q['intermediate'])))

        if split == 'train':
            for name in ('semantic', 'multihop', 'arithmetic'):
                for group in groups(base[name]):
                    keys = [prompt_key(q['model_input']) for q in group]
                    if seen.intersection(keys):
                        continue
                    seen.update(keys)
                    for q in group:
                        rows[name].append(dict(q, source='local', correct_ids=variants(q['intermediate'])))

        for source, patterns in BANKS.items():
            paths = sorted((ROOT / 'source' / source).glob(patterns[split == 'validation']))
            if not paths:
                raise FileNotFoundError(f'Missing {source} {split}')
            for path in paths:
                # Train rows usually lack options. Draw from the same kind first,
                # then the same family, without consulting the validation labels.
                questions = list(read(path))
                pools = defaultdict(dict)
                for q in questions:
                    word = q['intermediate'].strip()
                    if variants(word):
                        for kind in (q['kind'], None):
                            pools[kind][word.casefold()] = word
                pools = {k: list(v.values()) for k, v in pools.items()}

                for q in questions:
                    text = q['model_input']
                    key = prompt_key(text)
                    gold = q['intermediate'].strip()
                    correct = variants(gold)
                    if key in seen or not correct:
                        continue
                    seen.add(key)
                    answer = q.get('answer')
                    options = q.get('options')
                    if not options:
                        options = []
                        if answer and q['family'] not in ('ml_seq', 'wsbfull_ml', 'wsbfull_ml_st'):
                            options.append(str(answer))
                        for kind in (q['kind'], None):
                            pool = pools[kind]
                            options.extend(rng.sample(pool, min(8, len(pool))))
                    distractors = []
                    used = {gold.casefold()}
                    for option in options:
                        word = option.strip()
                        if word.casefold() not in used and variants(word):
                            distractors.append(variants(word)[0])
                            used.add(word.casefold())
                        if len(distractors) == 4:
                            break
                    if not distractors:
                        continue
                    ids = tok.encode(text, add_special_tokens=False)
                    meta = q.get('meta', {})
                    rows[subset(q['family'])].append(dict(
                        id=f"{source}/{q['family']}/{q['id']}", family=q['family'], source=source,
                        language=meta.get('lang'), model_input=text, images=[], pair_id=None,
                        read_position=len(ids)-1, read_token=tok.decode(ids[-1:]),
                        intermediate=gold, correct=correct[0], correct_ids=correct,
                        distractors=distractors, answer=str(answer) if answer is not None else None,
                        trace=None, target_step=None))

        data = DatasetDict({k: Dataset.from_list(v) for k, v in rows.items()})
        print(split, {k: len(v) for k, v in data.items()}, flush=True)
        data.save_to_disk(ROOT / 'expanded' / split)


if __name__ == '__main__':
    build()
