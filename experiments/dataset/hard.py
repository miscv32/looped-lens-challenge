"""Read local authored prompts. Each menu precedes five clues in target order."""
from .import_wsb import SOURCE


def additions():
    for section in (SOURCE / "hard.txt").read_text().strip().split("[")[1:]:
        family, body = section.split("]\n")
        lines = body.strip().splitlines()
        spelling = family == "misspell"
        assert len(lines) == (30 if spelling else 36)
        for i in range(30):
            if spelling:
                target, prompt = lines[i].split("|")
            else:
                start = i // 5 * 6
                menu = lines[start].split()
                target = menu[i % 5]
                prompt = lines[start + 1 + i % 5]
            if family == "poetry":
                prompt = f"A rhyming couplet:\n{prompt}\n"
            if family == "association":
                prompt += "\n\nSummarize the preceding story in one sentence."
            if family == "user_modeling":
                field = ["occupation"] * 3 + ["country of birth", "native language", "sport"]
                prompt += f" Write a short profile of me including my {field[i // 5]}."
            row = dict(id=f"local-{family}-{i:03}", family=family, prompt=prompt,
                       intermediate=target, language="en", answer=target if spelling or family == "poetry" else None)
            if not spelling:
                row.update(options=menu, task_type=family, rules="Count only a token naming an option.")
            yield row
