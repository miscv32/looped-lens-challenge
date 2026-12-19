"""Generate two-step calculations. The first result is the lens target."""

from itertools import product
from random import Random

BINARY = ("+", "-", "×", "÷")
CHAIN = BINARY + ("double", "triple", "halve", "square")
FAMILIES = {"arithmetic": BINARY, "chain": CHAIN}


def apply(op, x, n):
    if op == "+":
        return x + n
    if op == "-":
        return x - n
    if op in ("×", "double", "triple"):
        return x * n
    if op in ("÷", "halve"):
        return x // n if x % n == 0 else None
    if op == "square":
        return x * x
    raise ValueError(op)


def step(op, x, rng):
    """Choose an instruction and its operand, including implicit operands."""
    if op == "+":
        n = rng.randint(1, 99)
        return n, f"Add {n}."
    if op == "-":
        n = rng.randint(1, x - 1)
        return n, f"Subtract {n}."
    if op == "×":
        n = rng.randint(2, 12)
        return n, f"Multiply by {n}."
    if op == "÷":
        divisors = [d for d in range(2, 13) if x % d == 0]
        if not divisors:
            return None, None
        n = rng.choice(divisors)
        return n, f"Divide by {n}."
    return {
        "double": (2, "Double it."),
        "triple": (3, "Triple it."),
        "halve": (2, "Halve it."),
        "square": (None, "Square it."),
    }[op]


def options(target, excluded, count, rng, reversed_step=None):
    # Include errors in the units and tens columns, plus nearby values.
    pool = {target + sign * d for sign in (-1, 1) for d in (1, 2, 3, 5, 9, 10, 11, 20, 30, 50)}
    values = sorted(n for n in pool - excluded if 10 <= n <= 999)
    choices = [target]
    if reversed_step is not None and 10 <= reversed_step <= 999 and reversed_step not in excluded | {target}:
        choices.append(reversed_step)
        if reversed_step in values:
            values.remove(reversed_step)
    if len(values) < count - len(choices):
        return None
    choices.extend(rng.sample(values, count - len(choices)))
    rng.shuffle(choices)
    return list(map(str, choices))


def generate(family, count, seed, option_count=10):
    rng = Random(f"{family}:{seed}")
    pairs = list(product(FAMILIES[family], repeat=2))
    seen = set()
    pending = []
    while len(seen) < count:
        if not pending:
            pending = pairs.copy()
            rng.shuffle(pending)
        first, second = pending.pop()
        for _ in range(2000):
            x = rng.randint(2, 31 if first == "square" else 999)
            n, line1 = step(first, x, rng)
            if not line1:
                continue
            target = apply(first, x, n)
            if target is None or not 10 <= target <= 999:
                continue
            m, line2 = step(second, target, rng)
            if not line2:
                continue
            answer = apply(second, target, m)
            if answer is None:
                continue
            excluded = {x, n, m, answer}
            if target in excluded or not 1 <= answer <= 9999:
                continue
            if family == "arithmetic":
                prompt = f"Compute ({x} {first} {n}) {second} {m}. Reply with only the final number."
            else:
                prompt = (f"Apply these steps in order.\n{line1}\n{line2}\n"
                          f"Start with {x}.\nReply with only the final number.")
            if prompt in seen:
                continue
            # A common chain error is to apply the second instruction first.
            reverse = apply(second, x, m) if family == "chain" else None
            choices = options(target, excluded, option_count, rng, reverse)
            if choices:
                break
        else:
            # Some pairs run out early. Only six starts permit two squares.
            pairs.remove((first, second))
            if not pairs:
                raise ValueError("No unused questions remain. Reduce the count.")
            continue
        seen.add(prompt)
        yield dict(prompt=prompt, intermediate=str(target), answer=str(answer),
                   options=choices, groups={"first": first, "second": second})
