"""Synthetic development prompts independent of benchmark questions."""
import random

import torch


def mixed_development(tokenizer, seed):
    from experiments.tuned.jpp import development

    rng = random.Random(seed)
    prompts, targets = development(tokenizer, seed)
    prompts, targets = prompts[:16], targets[:16].tolist()
    families = {"color_mapping": 16}

    def add(family, prompt, answer):
        variants = [tokenizer.encode(prefix + answer, add_special_tokens=False)
                    for prefix in ("", " ")]
        ids = [row[0] for row in variants if len(row) == 1]
        if not ids:
            raise ValueError(f"No single token for {answer!r}")
        prompts.append(tokenizer.encode(prompt, add_special_tokens=False))
        targets.append([ids[0], ids[-1]])
        families[family] = families.get(family, 0) + 1

    places = [
        ("Tokyo", "Japan"), ("Rome", "Italy"), ("Paris", "France"), ("Berlin", "Germany"),
        ("Madrid", "Spain"), ("Lisbon", "Portugal"), ("Cairo", "Egypt"), ("Delhi", "India"),
        ("Beijing", "China"), ("Ottawa", "Canada"), ("Athens", "Greece"), ("Oslo", "Norway"),
        ("Stockholm", "Sweden"), ("Vienna", "Austria"), ("Warsaw", "Poland"), ("Lima", "Peru"),
    ]
    words = "river garden forest winter market summer silver paper window island music stone water bridge cloud flower".split()
    names = "Alice Bob Mary John David Sarah James Peter Anna Paul Lisa Tom Emma Rose Jack Sam".split()
    objects = "key book ring pen hat ball cup watch".split()
    for i, (city, country) in enumerate(places):
        add("geography", f"What is the currency of the country that contains {city}? The currency is", country)
        a, b, c = rng.sample(range(2, 10), 3)
        add("arithmetic", f"Calculate ({a} + {b}) × {c}. Give only the final result. Answer:", str(a + b))
        word = words[i]
        j = rng.choice([k for k in range(1, len(word) - 1) if word[k] != word[k+1]])
        typo = word[:j] + word[j+1] + word[j] + word[j+2:]
        add("spelling", f"Correct the typo '{typo}' and give the last letter of the corrected word. The letter is", word)
        name = names[i]
        people = rng.sample([n for n in names if n != name], 3) + [name]
        rng.shuffle(people)
        items = rng.sample(objects, 4)
        facts = " ".join(f"{n} owns the {item}." for n, item in zip(people, items))
        add("ownership", f"{facts} How many letters are in the name of the person who owns the {items[people.index(name)]}? Answer:", name)
        sequence = rng.sample([w for w in words if w != word], 4)
        index = rng.randrange(4)
        anchor = sequence[index]
        sequence.insert(index + 1, word)
        add("sequence", f"List: {', '.join(sequence)}. What is the first letter of the word immediately after {anchor}? Answer:", word)
    return prompts, torch.tensor(targets), families
