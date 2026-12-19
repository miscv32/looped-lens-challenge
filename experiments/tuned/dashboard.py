"""Offline comparison of finished tuned lens runs."""
import hashlib
from html import escape
import json
from pathlib import Path
from statistics import mean
from urllib.parse import quote

from experiments.benchmark.dashboard import write_page
from experiments.tuned.run import OUT


def curve(values, peak):
    points = " ".join(f"{2 + 156*i/max(1,len(values)-1):.2f},{33-30*v/peak:.2f}"
                      for i, v in enumerate(values))
    if len(values) == 1:
        points += " " + points
    label = f"Training KL from {values[0]:.4f} to {values[-1]:.4f}"
    return (f'<svg width="160" height="36" role="img" aria-label="{label}">'
            f'<title>{label}</title><path d="M2 33H158" stroke="#444"/>'
            f'<polyline points="{points}" fill="none" '
            'stroke="#4dabf7" stroke-width="2" stroke-linecap="round"/></svg>')


def layer_label(visit):
    # Inkling runs layers 6–17 three times before layer 18.
    if 6 <= visit < 42:
        loop, offset = divmod(visit - 6, 12)
        return f"layer {6 + offset} · loop {loop + 1}"
    return f"layer {visit if visit < 6 else visit - 24}"


def comparison(runs):
    args = runs[0][1]["args"]
    steps = args["steps"]
    peak = max(max(row) for _, run in runs for row in run["history"][:steps]) or 1
    headings = ['<th scope="col">validation KL</th>']
    for name, run in runs:
        headings.append(f'<th scope="col"><a href="{quote(name)}/run.json" '
                        f'title="learning rate {run["args"]["lr"]:g}">{escape(name)}</a></th>')
    rows = []
    for visit in [None, *sorted({v for _, run in runs for v in run["args"]["visits"]})]:
        label = "mean across layers" if visit is None else layer_label(visit)
        cells = [f'<th scope="row">{label}</th>']
        for _, run in runs:
            visits = run["args"]["visits"]
            if visit is not None and visit not in visits:
                cells.append("<td>—</td>")
                continue
            metrics = run["validation"]
            items = list(metrics.values()) if visit is None else [metrics[str(visit)]]
            tuned = mean(m["tuned_kl"] for m in items)
            base = mean(m["logit_kl"] for m in items)
            gain = (base - tuned) / base if base else None
            delta = f"{gain:+.1%}" if gain is not None else "—"
            style = ' class="best"' if tuned < base else ""
            bar = max(0, min(1, gain or 0))
            plot = ""
            if visit is not None:
                index = visits.index(visit)
                plot = curve([row[index] for row in run["history"][:steps]], peak)
            cells.append(f'<td{style} style="--score:{bar:.2%}">{tuned:.4f}'
                         f'<small>logit {base:.4f} · {delta}</small>{plot}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<div><table><thead><tr>{"".join(headings)}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def task_probe(output):
    data = output.parent.parent / "router" / "data"
    manifest = data / "rows.json"
    if not manifest.exists():
        return []
    folder = data / hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]
    metrics = folder / "metrics.json"
    if not metrics.exists():
        batches = len(list(folder.glob("batch-*.safetensors")))
        return ["<h2>task-probe</h2>",
                f"<p>{batches} of 6 activation batches saved · awaiting classification results</p>"]

    results = json.loads(metrics.read_text())["results"]
    sizes = sorted(results, key=int)
    link = quote(str(metrics.relative_to(output, walk_up=True)))
    sections = [f'<h2><a href="{link}">task-probe</a> · balanced accuracy</h2>']
    for key, label in (("held_out", "Held out · visual, numeric, semantic"),
                       ("cached", "Cached · numeric, semantic")):
        if key not in results[sizes[-1]]:
            continue
        columns = [results[size][key]["balanced_accuracy"] for size in sizes]
        headings = "".join(f'<th scope="col">{int(size)} per class</th>' for size in sizes)
        rows = []
        for visit in [None, *range(len(columns[0]))]:
            name = "mean · visits 43–47" if visit is None else f"{visit} · {layer_label(visit)}"
            values = [mean(col[43:48]) if visit is None else col[visit] for col in columns]
            cells = "".join(f'<td style="--score:{v:.2%}">{v:.1%}</td>' for v in values)
            rows.append(f'<tr><th scope="row">{name}</th>{cells}</tr>')
        sections.append(f'<p>{label}</p><div><table><thead><tr><th scope="col">visit</th>'
                        f'{headings}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
    return sections


def build(output=OUT):
    output.mkdir(parents=True, exist_ok=True)
    groups = {}
    for path in sorted(output.glob("*/run.json")):
        run = json.loads(path.read_text())
        if run.get("lens") == "j_lens":
            continue
        args = run["args"]
        # The validation windows follow the training windows in the token stream.
        key = (run["dataset"], run["revision"], run["model"], run["tokens_sha256"],
               args["steps"], args["length"], args["validation"], args["seed"])
        groups.setdefault(key, []).append((path.parent.name, run))
    sections = task_probe(output) + [comparison(runs) for runs in groups.values()]
    return write_page(output, "training", sections, "../../benchmark/fonts")


if __name__ == "__main__":
    print(build().resolve().as_uri())
