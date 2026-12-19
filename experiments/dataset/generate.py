"""Write public runner inputs and private scoring data for each family."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from .arithmetic import FAMILIES, generate

ROOT = Path(__file__).parent / "generated"
MODEL = "thinkingmachines/Inkling-2-Mini"


def write_family(root, family, rows, tokenizer):
    for split in ("public", "private"):
        (root / family / split).mkdir(parents=True, exist_ok=True)
    vocab = tokenizer.get_vocab()
    public = root / family / "public" / "questions.jsonl"
    private = root / family / "private" / "questions.jsonl"
    with public.open("w", encoding="utf8") as inputs, private.open("w", encoding="utf8") as labels:
        for i, row in enumerate(rows):
            for value in row["options"]:
                if value not in vocab or tokenizer.decode([vocab[value]]) != value:
                    raise ValueError(f"Expected one token for {value!r}")
            # Match the practice template, including the first assistant marker.
            text = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                    f"<|message_user|><|content_text|>{row['prompt']}<|end_message|><|message_model|>")
            ids = tokenizer.encode(text, add_special_tokens=False)
            question = dict(id=f"{family}-{i:05d}", model_input=text,
                            read_position=len(ids) - 1, read_token=tokenizer.decode(ids[-1:]))
            full = dict(**question, **row, family=family,
                        task_type="Find the number after the first of two operations.",
                        rules="A token must give the complete number. Do not combine tokens.")
            for file, record in ((inputs, question), (labels, full)):
                print(json.dumps(record, ensure_ascii=False), file=file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100, help="Questions per family")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--options", type=int, choices=(5, 10), default=10)
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    for family in [args.family] if args.family else FAMILIES:
        rows = list(generate(family, args.count, args.seed, args.options))
        write_family(args.output, family, rows, tokenizer)
        print(f"{family}: {len(rows)} questions in {args.output / family}")


if __name__ == "__main__":
    main()
