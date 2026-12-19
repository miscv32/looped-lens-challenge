"""Static vocabulary adjustments shared by the two benchmark presets."""

RULES = {
    "decimal": 5,
    "calendar": 5,
    "generic": -5,
    "calendar_words": (
        "monday tuesday wednesday thursday friday saturday sunday january february "
        "march april may june july august september october november december"
    ).split(),
    "generic_words": (
        "arithmetic algebra math mathematics calculation addition subtraction multiplication "
        "division integer integers number numbers calendar day days week weeks weekday "
        "weekdays month months year years summary summarize summarized"
    ).split(),
}


def token_bias(tokenizer, size):
    import torch

    words = {word: RULES[group] for group in ("calendar", "generic")
             for word in RULES[group + "_words"]}
    values = [0] * size
    for i in range(min(size, len(tokenizer))):
        token = tokenizer.decode([i]).strip().lower()
        values[i] = RULES["decimal"] if token.isdecimal() else words.get(token, 0)
    return torch.tensor(values, dtype=torch.int8)
