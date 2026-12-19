"""Regenerate Inkling's excluded token IDs for training and submission."""
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer


def main():
    model = "thinkingmachines/Inkling-2-Mini"
    tokenizer = AutoTokenizer.from_pretrained(model)
    # lm_head omits the padding rows present in the checkpoint vocabulary.
    width = AutoConfig.from_pretrained(model).text_config.unpadded_vocab_size
    blocked = set(range(width)) - set(tokenizer.get_vocab().values())
    blocked.update(tokenizer.all_special_ids)
    blocked.update(i for i, token in tokenizer.added_tokens_decoder.items() if token.special)
    blocked.intersection_update(range(width))
    for i in range(width):
        if i in blocked:
            continue
        text = tokenizer.decode([i])
        if "\ufffd" in text or not any(c.isalnum() for c in text):
            blocked.add(i)

    path = Path(__file__).parent / "submission" / "blocked_ids.txt"
    path.write_text("".join(f"{i}\n" for i in sorted(blocked)))
    print(f"Blocked {len(blocked)} of {width} logits")


if __name__ == "__main__":
    main()
