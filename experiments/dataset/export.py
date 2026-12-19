"""Package only the training pool, balanced sample, validation and referenced images."""
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

from datasets import concatenate_datasets
from transformers import AutoConfig

from . import ROOT, load
from .download import REVISIONS

OUT = ROOT / 'hub'


def export():
    (OUT / 'data').mkdir(parents=True, exist_ok=True)
    (OUT / 'images').mkdir(exist_ok=True)
    width = AutoConfig.from_pretrained('thinkingmachines/Inkling-2-Mini',
                                       local_files_only=True).text_config.unpadded_vocab_size
    mask = ROOT.parents[1] / 'submission/blocked_ids.txt'
    blocked = set(map(int, mask.read_text().split()))
    copyfile(mask, OUT / mask.name)
    photos = set()
    for split in ('train', 'full', 'validation'):
        parts = load(split)
        data = concatenate_datasets([ds.add_column('category', [name]*len(ds))
                                     for name, ds in parts.items()])
        for batch in data.select_columns(['correct', 'correct_ids', 'distractors', 'images']).iter(4096):
            for gold, variants, wrong, paths in zip(*[batch[k] for k in
                                                     ('correct', 'correct_ids', 'distractors', 'images')]):
                if gold not in variants or any(i in blocked or not 0 <= i < width for i in variants + wrong):
                    raise ValueError((gold, variants, wrong))
                photos.update(paths)
        data.to_parquet(OUT / 'data' / f'{split}.parquet')
        print(split, len(data), flush=True)
    paths = sorted(photos)
    for i in range(0, len(paths), 1000):
        with ZipFile(OUT / 'images' / f'patches-{i//1000:02d}.zip', 'w') as archive:
            for path in paths[i:i+1000]:
                archive.write(ROOT / 'hf' / path, path)
    print(len(paths), 'photos')
    for name in [*REVISIONS, 'wsb']:
        target = OUT / 'notices' / name
        target.mkdir(parents=True, exist_ok=True)
        for file in (ROOT / 'source' / name).iterdir():
            if file.name in ('LICENSE', 'LICENSE.md', 'NOTICE.md', 'README.md'):
                copyfile(file, target / file.name)
    card = Path(__file__).with_name('hub.md').read_text()
    (OUT / 'README.md').write_text(card + ''.join(
        f'- [inkling2-mini-{name}](https://huggingface.co/datasets/garipovroma/inkling2-mini-{name}/tree/{rev})\n'
        for name, rev in REVISIONS.items()))


if __name__ == '__main__':
    export()
