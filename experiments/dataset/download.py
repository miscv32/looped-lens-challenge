"""Fetch the published question files and their source notices for expand.py."""
from huggingface_hub import snapshot_download

from . import ROOT
from .expand import BANKS

REVISIONS = {
    'public-bridges-bravo': '65671f92475e151bb503385b10bd7249c44d8ddd',
    'dfamilies-echo': 'a9cfe7704ea0ea0c6557981557b3dc745b5c994a',
    'golf': '0c20d2a817c45fd1b039acac912e094ea503d5d1',
    'restart-families': '69c148e5ad5e31bc893daece23d7c5854c812370',
}

if __name__ == '__main__':
    for name, revision in REVISIONS.items():
        snapshot_download(
            f'garipovroma/inkling2-mini-{name}', repo_type='dataset', revision=revision,
            local_dir=ROOT / 'source' / name,
            allow_patterns=[*BANKS[name], 'README.md', 'LICENSE*'],
        )
