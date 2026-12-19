"""Rebuild the offline benchmark comparison from completed named runs."""
from html import escape
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

OUT = Path(__file__).with_name("output")


def comparison(cards):
    cards.sort(key=lambda c: -c["overall"]["score"])
    headings = ['<th scope="col">family</th>']
    for card in cards:
        run = card["run"]
        name = escape(run["experiment"])
        visits = ", ".join(map(str, run["visits"]))
        headings.append(f'<th scope="col"><a href="{name}/score.json">{name}</a>'
                        f'<small title="layer visits">{visits}</small></th>')

    families = cards[0]["families"]
    rows = []
    keys = [None]
    if any("practice" in c for c in cards):
        keys.append("practice")
    for metric in ("held_out", "image_recall"):
        if any(metric in c for c in cards):
            keys.append(metric)
    keys.extend(sorted(families, key=lambda k: (-families[k]["weight"], k)))
    for key in keys:
        if key is None:
            label, items = "weighted score", [c["overall"] for c in cards]
        elif key in ("held_out", "image_recall"):
            label = "SFT held-out text" if key == "held_out" else "SFT image recall@10"
            items = [c.get(key) for c in cards]
        elif key == "practice":
            label, items = "practice (separate)", [c.get("practice") for c in cards]
        else:
            label = f'{escape(key.replace("_", " "))} <span>{families[key]["weight"]:.2%}</span>'
            items = [c["families"][key] for c in cards]
        scores = [item["score"] for item in items if item is not None]
        cells = [f'<th scope="row">{label}</th>']
        for item in items:
            if item is None:
                cells.append("<td>—</td>")
                continue
            score = item["score"]
            best = ' class="best"' if score == max(scores) and score > min(scores) else ""
            tip = f'{item["passed"]}/{item["n"]} passed'
            cells.append(f'<td{best} title="{tip}" style="--score:{score:.2%}">{score:.4f}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<div><table><thead><tr>{"".join(headings)}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def patch_table(card):
    patch = card["patch"]
    run = card["run"]
    rows = []
    summary = ""
    if "pooled" in patch:
        pooled = patch["pooled"]
        change = pooled["versus_zero"]
        low, high = change["ci95"]
        summary = (f'<p>Pooled recall {pooled["recall"]:.2%} · change from patch-zero '
                   f'{100 * change["delta"]:+.2f} pp (95% paired image bootstrap '
                   f'{100 * low:+.2f} to {100 * high:+.2f} pp)</p>')
    for family, item in patch["families"].items():
        budget = f'{item["mean_slots"]:.2f} avg' if item["k"] == "adaptive" else item["k"]
        rows.append(f'<tr><th scope="row">{escape(family)} @{budget}</th>'
                    f'<td>{item["recall"]:.2%}</td><td>{item["macro_recall"]:.2%}</td>'
                    f'<td>{item["baseline"]:.2%}</td></tr>')
    return (f'<h2>{escape(run["experiment"])} · ADE20K decoder · separate from weighted score</h2>'
            f'<p>{patch["patches"]:,} patches from {patch["images"]} test images. '
            f'The router selected {patch["routed"]}/{patch["routing_samples"]} patches with visit 42 cached '
            f'and {run["text_patch_routes"]}/{run["text_samples"]} text reads including practice.</p>'
            f'{summary}<div><table><thead><tr><th>family</th><th>recall</th><th>macro recall</th>'
            '<th>frequency baseline (4/4/2)</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>')


def build(output=OUT):
    output.mkdir(exist_ok=True, parents=True)
    groups = {}
    for path in sorted(output.glob("*/score.json")):
        card = json.loads(path.read_text())
        run = card["run"]
        key = (run["dataset_sha256"], run["judge_model"])
        groups.setdefault(key, []).append(card)
    tables = []
    for (dataset, judge), cards in groups.items():
        if len(groups) > 1:
            tables.append(f'<h2>{escape(judge)} · {escape(dataset[:10])}</h2>')
        if "fixed_e" in cards[0]["overall"]:
            tables.append("<p>Dataset E skipped · fixed at 2% with 20% weight</p>")
        tables.append(comparison(cards))
        tables.extend(patch_table(card) for card in cards if "patch" in card)
    return write_page(output, "benchmarks", tables, "../fonts")


def write_page(output, title, tables, fonts):
    page = Path(__file__).with_suffix(".html").read_text()
    page = page.replace("<!-- title -->", title).replace("<!-- fonts -->", fonts)
    with NamedTemporaryFile("w", dir=output, delete=False) as tmp:
        tmp.write(page.replace("<!-- results -->", "\n".join(tables) or "No completed runs."))
    target = output / "index.html"
    Path(tmp.name).replace(target)
    return target


def open_dashboard(page=None):
    import shutil
    import subprocess
    import webbrowser

    page = (page or build()).resolve()
    if shutil.which("wslpath") and shutil.which("powershell.exe"):
        path = subprocess.check_output(["wslpath", "-w", str(page)], text=True).strip()
        print(path)
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                        "Invoke-Item -LiteralPath '" + path.replace("'", "''") + "' -ErrorAction Stop"],
                       check=True)
    else:
        print(page.as_uri())
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    print(build().resolve().as_uri())
