"""Exact integer traces. Read a hidden step for chains and the result for singles."""
from random import Random


def examples(chat):
    rng = Random(19)
    seen = set()
    for i in range(200):
        depth = [1, 2, 2, 3, 4][i % 5]
        while True:
            start = rng.randint(8, 99)
            values = [start]
            expr = str(start)
            instructions, code, pipeline, ledger, literals = [], [], [], [], [start]
            for step in range(depth):
                a = values[-1]
                b = rng.randint(2, 30)
                ops = [('+', b, a+b, f'add {b}', f'raise the total by {b}'),
                       ('-', b, a-b, f'subtract {b}', f'take away {b}')]
                for n in rng.sample(range(2, 10), 8):
                    if a % n == 0:
                        ops.append(('/', n, a//n, f'divide by {n}', f'split into {n} equal parts and keep one'))
                        break
                m = rng.randint(2, 7)
                ops.append(('*', m, a*m, f'multiply by {m}', f'scale the result by {m}'))
                op, n, val, short, long = rng.choice(ops)
                values.append(val)
                literals.append(n)
                expr = f'({expr} {op} {n})'
                instructions.append(rng.choice([short, long]))
                code.append(f'x = x {op} {n}')
                pipeline.append(f'{op}{n}')
                event = {'+': f'receives {n} more', '-': f'gives away {n}',
                         '*': f'multiplies the stock by {n}',
                         '/': f'keeps one of {n} equal shares'}[op]
                ledger.append(event)
            if min(values) < 2 or max(values) > 999 or len(set(values)) != len(values):
                continue
            if set(values[1:]) & set(literals) or expr in seen:
                continue
            seen.add(expr)
            break

        target_step = rng.randrange(1, depth) if depth > 1 else 1
        gold = values[target_step]
        steps = ', then '.join(instructions)
        formulas = [
            f'What is {expr[1:-1]}?',
            f'Start at {start}. {steps.capitalize()}. What number remains?',
            f"Trace this program. What is printed?\nx = {start}\n" + '\n'.join(code) + '\nprint(x)',
            f"Apply the operations from left to right.\n{start} → " + ' → '.join(pipeline) + ' → ?',
            f"A shop starts with {start} books. It " + ', then '.join(ledger) + '. How many books are left?',
            f"Input: {start}\n" + '\n'.join(f'{j}. {s}' for j,s in enumerate(instructions,1)) + '\nOutput:',
            f"A machine will {steps}. What does it return for an input of {start}?",
            f'Evaluate exactly: {expr} =',
        ]
        # Eight formats cycle independently of depth.
        prompt = formulas[i % len(formulas)]
        text = chat(prompt + ' Reply with just the final number.') if i % 3 else prompt
        near = [gold+d for d in (-1, 1, -2, 2, -5, 5, -10, 10, -3, 3, -4, 4, 7, 8, 9)
                if 0 <= gold+d <= 999 and gold+d not in literals+values]
        yield dict(id=f'math-{i:03}', family='arithmetic' if depth == 1 else 'chain',
                   model_input=text, intermediate=str(gold), answer=str(values[-1]),
                   alternatives=list(map(str, rng.sample(near, 4))), trace=values, target_step=target_step)
