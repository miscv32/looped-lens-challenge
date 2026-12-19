"""Local training only. Fetch the contiguous norm and unembedding from the public checkpoint."""
import json
import os
from tempfile import NamedTemporaryFile

import requests
import torch

from experiments.tuned.run import OUT, MODEL

REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
URL = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/model-00001-of-00001.safetensors"
VOCAB = 200058
WIDTH = 2304


def download(path):
    def read(start, end):
        with requests.get(URL, headers={"Range": f"bytes={start}-{end-1}"}, stream=True, timeout=120) as r:
            if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{end-1}/"):
                raise RuntimeError(f"Expected HTTP range {start}:{end}, got HTTP {r.status_code}")
            if len(r.content) != end - start:
                raise ValueError("Truncated checkpoint range")
            return r.content

    header = read(0, 1 << 20)
    base = 8 + int.from_bytes(header[:8], "little")
    index = json.loads(header[8:base])
    norm, head = (index[f"model.llm.{key}.weight"] for key in ("norm", "unembed"))
    if (norm["dtype"] != "BF16" or head["dtype"] != "BF16" or norm["shape"] != [WIDTH]
            or head["shape"] != [201024, WIDTH] or norm["data_offsets"][1] != head["data_offsets"][0]):
        raise ValueError("Unexpected checkpoint layout")
    start = base + norm["data_offsets"][0]
    end = base + head["data_offsets"][0] + VOCAB * WIDTH * 2
    chunk = 64 << 20
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            for i in range(start, end, chunk):
                f.write(read(i, min(end, i + chunk)))
                print(f"Frozen head {f.tell()/(end-start):.0%}", flush=True)
            f.close()
            os.replace(f.name, path)
        except BaseException:
            os.unlink(f.name)
            raise


def frozen_head():
    path = OUT / f".head-{REVISION}.bf16"
    if not path.exists():
        download(path)
    data = torch.from_file(str(path), dtype=torch.bfloat16, size=(VOCAB+1)*WIDTH).view(-1, WIDTH)
    return data[0].float(), data[1:]


if __name__ == "__main__":
    frozen_head()
