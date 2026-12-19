"""Run with .venv/bin/python -m experiments.dataset.build from the repo root."""
import json
from pathlib import Path

from datasets import Dataset, DatasetDict
from transformers import AutoProcessor

from . import ROOT, ade, arithmetic, groups

SEMANTIC = 'association poetry multilingual multilingual_st user_modeling user_extra knowledge_cutoff role_bound_association'
MULTIHOP = 'multihop_st model_multihop multilingual_multihop'


def read(path):
    with path.open() as f:
        yield from map(json.loads, f)


def wsb(names):
    for name in names.split():
        yield from read(ROOT / 'source/wsb' / f'{name}.jsonl')


def build():
    processor = AutoProcessor.from_pretrained('thinkingmachines/Inkling-2-Mini')
    tok = processor.tokenizer
    image_id = tok.convert_tokens_to_ids(processor.image_token)

    def chat(content):
        return tok.apply_chat_template([dict(role='user', content=content)], tokenize=False,
                                       reasoning_effort='none', add_generation_prompt=True)

    # Prefer the exact spelling, then allow the case variants accepted by the judge.
    def token(word):
        forms = dict.fromkeys([word, word.capitalize(), word.lower(), word.upper()])
        for form in forms:
            for prefix in ([''] if word.isdecimal() else [' ', '']):
                ids = tok.encode(prefix + form, add_special_tokens=False)
                if len(ids) == 1 and tok.decode(ids).strip().casefold() == word.casefold():
                    return ids[0]
        raise ValueError(f'No single token for {word!r}')

    seen = set()

    def prepare(q):
        text, gold = q['model_input'], q['intermediate']
        key = (' '.join(text.casefold().split()), tuple(q.get('images', [])))
        if key in seen:
            raise ValueError(f"Duplicate prompt {q['id']}")
        seen.add(key)
        ids = tok.encode(text, add_special_tokens=False)
        pos = ids.index(image_id) + q['patch'] if 'patch' in q else len(ids)-1
        options = q.get('alternatives') or q['eval_options']
        distractors = [token(w) for w in options if w.casefold() != gold.casefold()]
        correct = token(gold)
        if not distractors or len(set([correct, *distractors])) != 1 + len(distractors):
            raise ValueError(q['id'])
        return dict(id=q['id'], family=q['family'], language=q.get('language') or 'en',
                    model_input=text, images=q.get('images', []), read_position=pos,
                    read_token=tok.decode([ids[pos]]), pair_id=q.get('pair_id'),
                    intermediate=gold, correct=correct, distractors=distractors,
                    answer=str(q['answer']) if q.get('answer') is not None else None,
                    trace=q.get('trace'), target_step=q.get('target_step'))

    path = ROOT / 'hf'
    custom = Path(__file__).with_name('source') / 'multihop_multilingual.jsonl'
    sources = dict(semantic=wsb(SEMANTIC), multihop=[*wsb(MULTIHOP), *read(custom)],
                   arithmetic=arithmetic.examples(chat),
                   image=ade.examples(path, processor.image_token, chat))
    data = DatasetDict()
    for name, rows in sources.items():
        data[name] = Dataset.from_list([prepare(q) for q in rows])
        print(name, len(data[name]), 'questions,', sum(1 for _ in groups(data[name])), 'scoring units')
    ids = [key for split in data.values() for key in split['id']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate IDs')
    data.save_to_disk(path)


if __name__ == '__main__':
    build()
