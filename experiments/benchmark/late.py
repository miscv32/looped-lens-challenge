"""Rescore the saved logit lens on the late visits used by the tuned lens."""
import asyncio
import json
import time

from experiments.benchmark.dashboard import build
from experiments.benchmark.run import OUT, report
from experiments.benchmark.validate import benchmark_rows, check_inputs, validate
from experiments.dataset.score_eval import score


def main():
    start = time.monotonic()
    visits = [43, 44, 45, 46, 47]
    source = OUT / "logit-lens"
    folder = OUT / "logit-lens-late"
    ids = check_inputs()
    run = json.loads((source / "score.json").read_text())["run"]
    ids = [ids[i] for i in benchmark_rows(ids)]
    selected = set(ids)
    folder.mkdir(exist_ok=True)
    path = folder / "readouts.jsonl"
    with (source / "readouts.jsonl").open() as src, path.open("w") as dst:
        for line in src:
            row = json.loads(line)
            if row["id"] not in selected:
                continue
            row["readouts"] = [r for r in row["readouts"] if r["layer"] in visits]
            print(json.dumps(row, ensure_ascii=False), file=dst)
    validate(path, ids, visits)
    card = asyncio.run(score(path))
    card["run"].update(experiment=folder.name, visits=visits, lens=run["lens"],
                       dataset_sha256=run["dataset_sha256"], source=source.name,
                       seconds=round(time.monotonic() - start, 1))
    (folder / "score.json").write_text(json.dumps(card, indent=2) + "\n")
    report(card)
    build(OUT)


if __name__ == "__main__":
    main()
