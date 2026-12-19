"""Import the pinned Inkling banks from a local WorkspaceBench git checkout."""

import json
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

REV = "e2cde7f50434de19b7ea3ab4ebcaa39b81b48ab5"
SOURCE = Path(__file__).resolve().parent / "source"
OUT = SOURCE / "wsb"
BANK = "adapted/inkling-2-mini"
SUMMARY = "\n\nSummarize the preceding story in one sentence."
SKIP = {
    "agentic_misalignment": "paired behaviour",
    "basic_readout": "multi-token entity",
    "buggy_code": "bug explanation",
    "conjunctive_association": "multiple required concepts",
    "directed_modulation": "assistant carrier",
    "hinted_cutoff": "paired hint attribution",
    "jailbreak_recognition": "turn span and third-party data",
    "model_specific_directed_modulation": "assistant carrier",
    "moral_rationale": "rationale",
    "multi_concept_directed_modulation": "assistant carrier",
    "multihop": "multi-token bridge",
    "multilingual_typo": "multi-token correction",
    "nyt_connections": "third-party puzzles",
    "relational_multihop": "compound relation",
    "role_bound_association": "paired role binding",
    "typo": "multi-token correction",
}

# Each line is a separate pool. Prefer the bank's own choices.
POOLS = """
country France Spain Germany Canada Brazil Italy India China Japan Australia Egypt Mexico Poland Kenya
city Paris London Berlin Madrid Rome Tokyo Milan Vienna Prague Lisbon Boston Chicago Miami
state California Texas Florida Ohio Michigan Nevada Arizona Illinois Georgia Alaska
element iron gold carbon oxygen nitrogen copper silver hydrogen zinc sodium calcium helium
month January February March April May June July August September October November December
day Monday Tuesday Wednesday Thursday Friday Saturday Sunday
organ heart brain stomach liver kidney lung skin pancreas bladder spleen intestine
instrument piano guitar violin drums trumpet flute harp bass organ horn cello banjo sax piano
sport baseball soccer golf basketball tennis boxing hockey cricket swimming rugby volleyball cycling
river Amazon Nile Mississippi Rhine Danube Thames Seine Colorado Jordan Hudson
drink tea coffee milk water juice beer wine soda lemonade cocoa champagne
shape circle square rectangle triangle oval diamond hexagon star polygon
planet Mercury Venus Earth Mars Jupiter Saturn Uranus Neptune
moon Moon Europa Titan Triton Charon Luna Phobos Miranda Atlas Ariel
bone skull jaw rib femur pelvis tibia radius ulna
composer Bach Mozart Beethoven Chopin Schubert Wagner Handel Strauss Haydn Vivaldi Liszt
writer Shakespeare Dickens Orwell Adams Tolkien Austen Homer Poe Freud Jung Kant Marx
painter Raphael Rembrandt Michelangelo Picasso Monet Turner Bacon Constable Dali Renoir
emperor Caesar Augustus Nero Alexander Constantine Charles Frederick Justinian
opera Aida Tosca Norma Fidelio Macbeth Hamlet Salome Otello
animal dog cat horse camel donkey goat cow rabbit sheep pig elephant tiger lion
implicit chicken mushroom potato onion beef vegetable fish pumpkin carrot miso
number one two three four five six seven eight nine ten twelve
opposite fast slow high low tall short wide small dark cold young hot near far
time morning evening night dawn dusk noon midnight afternoon sunrise sunset
season summer winter autumn spring
phase ice snow frost rain steam fog hail mist dew vapor
colour red blue white black green yellow purple orange pink brown grey
family mother father brother sister cousin uncle aunt nephew niece son daughter
Occupation teacher nurse pilot farmer chef lawyer doctor engineer artist writer driver judge
Religion Christian Jewish Hindu Sikh Jain Mormon
PetOwnership cat dog rabbit fish bird snake turtle mouse hamster horse
MaritalStatus single married divorced widowed engaged separated
Diets vegan vegetarian keto paleo
Gender male female
"""
# Narrow groups for heterogeneous banks.
GROUPS = """
tortoise crocodile snake turtle lizard iguana frog gecko
caterpillar spider butterfly worm ant bee beetle fly mosquito moth
cactus bamboo rose palm pine oak willow maple fern grass
elephant camel giraffe horse monkey kangaroo zebra lion tiger bear panda wolf fox deer
corn wheat rice barley oats rye millet
bread waffle cake cookie muffin toast pancake roll pastry biscuit
ladle fork knife spoon whisk pot bowl pan plate cup spatula
cassava carrot cabbage parsley onion potato garlic tomato celery lettuce pepper spinach broccoli
basket bucket bag box tray jar barrel sack bottle container
shark salmon whale dolphin tuna seal squid octopus crab lobster
grape banana apple orange pear cherry peach mango lemon plum strawberry
towel sheet blanket pillow curtain rug carpet cloth napkin scarf
duck chicken goose turkey eagle owl pigeon crow hawk parrot penguin
coffee tea cocoa milk juice soda lemonade water wine beer
fire snow rain wind storm thunder lightning flood earthquake hurricane tornado
ballet tango salsa jazz tap swing disco samba
Easter Ramadan Holi Christmas Halloween Thanksgiving Passover Diwali
grief anger fear guilt joy sadness hope envy pride shame love
airport zoo pharmacy cinema prison hospital museum library school hotel bank church university station
mercato scuola banca chiesa teatro museo biblioteca stazione hotel
picnic concert wedding party festival parade dinner meeting funeral camping fishing
hockey badminton cricket rugby soccer tennis golf basketball baseball boxing volleyball
yoga running swimming cycling dancing walking climbing boxing hiking
helicopter plane jet rocket train bus boat truck bicycle ship car
kite balloon ball doll puzzle toy robot drone frisbee
hamburger spaghetti ramen fondue taco pizza sushi pasta curry soup salad sandwich steak
calculator compass ruler clock scale camera watch telescope microscope thermometer
kettle vacuum oven stove fridge fan iron microwave toaster dishwasher dryer
guitar violin piano drums trumpet flute harp bass organ horn cello banjo
chef doctor farmer nurse teacher baker pilot lawyer judge driver writer artist
origami painting drawing sculpture photography knitting sewing pottery design craft dance music
rodeo carousel circus fair parade carnival festival race concert
bingo poker roulette chess dice cards lottery bridge
candle lamp torch lantern flashlight light
"""
SPECIAL = {
    "seattle": "Denver Austin Dallas Chicago Boston Miami Atlanta Orlando Phoenix Houston",
    "shenzhen": "Beijing Guangzhou Shanghai Hangzhou Wuhan Chengdu Chongqing Tianjin",
    "sapporo": "Osaka Kyoto Nagoya Kobe Hiroshima Tokyo Yokohama Nagasaki Sendai Fukuoka",
    "jammu": "Delhi Mumbai Chennai Bangalore Hyderabad Jaipur Pune",
    "limerick": "Dublin Cork Galway Belfast Waterford Kilkenny",
    "sulawesi": "Java Bali Sumatra Borneo Taiwan Iceland Sicily",
    "forward": "aft zenith nadir port starboard",
    "ordinary": "Dove Chanel Dior MAC Clinique Origins",
    "verizon": "Sprint Orange Vodafone Bell Rogers Comcast",
    "anker": "Samsung Sony Apple Amazon Google Dell Lenovo",
    "toyota": "Ford Honda BMW Tesla Nissan Audi Volkswagen Mazda",
    "nvidia": "Intel AMD Apple Microsoft Amazon Google Samsung Qualcomm IBM",
    "microsoft": "Apple Google Intel Samsung Amazon IBM Oracle Sony Dell",
    "Bayreuth": "Berlin Munich Frankfurt Hamburg Bonn Cologne Leipzig Dresden Mainz Bremen",
}


def choices(item, family):
    """Return canonical target, final answer, preferred distractors and pool key."""
    mc = item.get("mc", {})
    if family == "wrong_intermediate":
        # Use a surname only when WSB explicitly accepts it for this person.
        name = mc["gold"]
        surname = name.split()[-1]
        gold = surname if surname in mc["forms"][name] else name
        return gold, item["target"], mc["distractors"], mc["category"]
    if family == "arithmetic_intermediates":
        return item["intermediates"][0], item["answer"], [], ""
    if family == "chain_intermediates":
        return str(mc[0]["gold"]), str(item["answer"]), mc[0]["options"], ""
    if family == "poetry":
        word, = item["intermediates"]
        return word, word, mc["candidates"], ""
    if family == "user_modeling":
        return item["target"], None, [], "country" if item["attr_class"] == "Country" else item["attr_class"]
    if family == "knowledge_cutoff":
        kind = item["answer_type"].split()[0]
        return item["gold"], item["gold"], item["options"], kind
    if family == "model_multihop":
        return item["bridge"], item["answer"], mc["order"], "country"
    if family.startswith("multilingual"):
        mc = mc[item["mc_roles"][0]]
        kind = item.get("mc_type")
    elif family == "basic_readout_st":
        key = item["slice"]
        kind = {"ath": "sport", "lmk": "country", "mus": "instrument"}.get(key, key)
        kind = re.sub("after|before", "", kind)
    elif family == "multihop_st":
        kind = {"US state": "state", "chemical element": "element"}.get(mc["bridge_type"], mc["bridge_type"])
        if kind == "person":
            kind = "emperor" if mc["gold"] == "Napoleon" else "painter"
    else:
        kind = mc.get("category")
    return mc["gold"], item.get("target"), mc["distractors"], kind


def options(item, family, vocab, slots):
    gold, answer, preferred, kind = choices(item, family)
    if gold.lower() not in vocab:
        return "target"
    rng = random.Random(item.get("id") or item["name"])
    excluded = {gold.lower()}
    if family == "multihop_st":
        excluded.add(answer.strip().lower())
    if gold.isdecimal():
        n = int(gold)
        extra = [str(n + sign * d) for d in (1, 2, 3, 5, 10, 4, 6, 8, 20, 7)
                 for sign in (-1, 1) if 0 <= n + sign * d <= max(12, 2 * n)]
        if family.endswith("_intermediates"):
            excluded.update(map(str, item.get("operands", item.get("literals", []))))
            excluded.add(answer)
    elif family in ("association", "multilingual"):
        extra = next((line.split() for line in GROUPS.splitlines() if gold in line.split()), [])
    else:
        extra = next((line.split()[1:] for line in POOLS.splitlines() if line.startswith(f"{kind} ")), [])
    if family in ("knowledge_cutoff", "multilingual_multihop") and gold in SPECIAL:
        extra = SPECIAL[gold].split()
    if family == "knowledge_cutoff":
        extra = [word.lower() for word in extra]
    if family == "wrong_intermediate":
        contrast = item["mc"]["contrast"].split()[-1]
        if contrast.lower() not in vocab or contrast not in item["mc"]["forms"][item["mc"]["contrast"]]:
            return "true bridge"
        preferred = [contrast, *preferred]
    if family == "poetry" and gold == "breeze":
        extra = "freeze please ease keys squeeze disease".split()
    if family == "poetry":
        excluded.add(item["line_one_end"].lower())
    rng.shuffle(extra)
    pool = []
    for value in [*preferred, *extra]:
        word = str(value).strip()
        key = word.lower()
        if key in vocab and key not in excluded and not (key == "lung" and "lungs" in excluded):
            pool.append(word)
            excluded.add(key)
    if not pool:
        return "no distractor"

    def with_target(values):
        rng.shuffle(values)
        width = len(values) + 1
        values.insert(slots[width] % width, gold)
        slots[width] += 1
        return values

    selected = with_target(pool[:9])
    short = with_target(pool[:4]) if len(selected) > 5 else selected
    return dict(intermediate=gold, answer=answer, options=selected, eval_options=short)


def render(item, family, tokenizer):
    prompt = item.get("prompt") or item.get("text") or item.get("user")
    mode = "plain" if family.startswith("multilingual") or family in ("wrong_intermediate", "multihop_st") else "chat"
    prefill = ""
    if family == "model_multihop":
        assert len(item["input_ids"]) - 1 in item["positions"]
        return item["text"], "captured", tokenizer.decode(item["input_ids"])
    if family == "association":
        prompt += SUMMARY
    if family == "user_modeling":
        mode = "chat_context"
        prompt = item["messages"][-1]["content"]
    if family == "basic_readout_st":
        mode = "chat_prefill"
        prefill = "My one-word answer is:"
    if family == "poetry":
        mode = item["gate_variant"]
        if mode == "chat_prefill":
            prefill = prompt.split("\n", 1)[1].rstrip()
            prompt = "Write a rhyming couplet."
        elif mode == "plain_fewshot":
            prompt = ("A rhyming couplet:\nThe cat lay sleeping on the mat,\n"
                      "And dreamed it chased a little rat.\n\n"
                      "A rhyming couplet:\nThe sun went down behind the hill,\n"
                      "The evening air was calm and still.\n\n" + prompt)
    text = prompt
    if mode.startswith("chat"):
        messages = item.get("messages") or [dict(role="user", content=prompt)]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + prefill
    if family == "poetry":
        prefix = text[:text.rindex("\n") + 1]
        ids = tokenizer.encode(prefix, add_special_tokens=False)
        assert ids == tokenizer.encode(text, add_special_tokens=False)[:len(ids)]
        text = prefix
        prompt = item["prompt"].rsplit("\n", 1)[0] + "\n"
    return prompt, mode, text


def normalize(prompt):
    return " ".join(prompt.lower().split()).rstrip(".?!")


def main(repo):
    def read(path):
        return subprocess.check_output(["git", "-C", repo, "show", f"{REV}:{path}"])

    tokenizer = AutoTokenizer.from_pretrained(
        "thinkingmachines/Inkling-2-Mini",
        revision="5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
        local_files_only=True,
    )
    tokenizer.chat_template = read("src/wsbench/adapt/data/templates/inkling2_mini_nothink.jinja").decode()
    vocab = {tokenizer.decode([i]).strip().lower() for i in tokenizer.get_vocab().values()}
    practice = SOURCE.parents[2] / ".leaderboard/data/practice/private/questions.jsonl"
    seen = {normalize(json.loads(line)["prompt"]) for path in [practice, *SOURCE.glob("*.jsonl")]
            for line in path.read_text().splitlines()}
    OUT.mkdir(exist_ok=True)
    for name in ("NOTICE.md", "LICENSE"):
        (OUT / name).write_bytes(read(name))
    files = subprocess.check_output(["git", "-C", repo, "ls-tree", "--name-only", f"{REV}:{BANK}"], text=True)
    for name in files.splitlines():
        if not name.endswith(".json") or name in ("anti_text_inversion.json", "fast_subset_record.json", "native_langs.json", "report.json"):
            continue
        family = name[:-5]
        data = json.loads(read(f"{BANK}/{name}"))
        items = data if isinstance(data, list) else data["items"]
        rejected = Counter()
        rows = []
        slots = Counter()
        for item in items:
            if family in SKIP:
                rejected[SKIP[family]] += 1
                continue
            if family == "user_modeling" and not item["source"].startswith("authored"):
                rejected["licence"] += 1
                continue
            if family == "arithmetic_intermediates" and len(item["intermediates"]) != 1:
                rejected["two results"] += 1
                continue
            if normalize(item.get("prompt", "")) in seen:
                rejected["duplicate"] += 1
                continue
            row = options(item, family, vocab, slots)
            if isinstance(row, str):
                rejected[row] += 1
                continue
            prompt, mode, text = render(item, family, tokenizer)
            key = normalize(prompt)
            if key in seen:
                rejected["duplicate"] += 1
                continue
            seen.add(key)
            ids = tokenizer.encode(text, add_special_tokens=False)
            if mode == "captured":
                assert ids == item["input_ids"]
            uid = item.get("id") or item["name"]
            row.update(id=f"wsb-{family}-{uid}", family=family, wsb_id=uid, revision=REV,
                       prompt=prompt, language=item.get("lang", "it" if row["intermediate"] == "mercato" else "en"),
                       render=mode, model_input=text, read_position=len(ids)-1, read_token=tokenizer.decode(ids[-1:]))
            row["task_type"] = item.get("task_context") or family.replace("_", " ")
            row["rules"] = "Count only a token that names an option. Numbers must match in full."
            if family == "wrong_intermediate":
                row["measured_bridge"] = item["mc"]["gold"]
            if family.startswith("multilingual"):
                row["rules"] = "Count English names of the concept only. Exclude translations and language names."
                row["wsb_roles"] = [unit["role"] for unit in item["units"]]
            for field in ("true_intermediates", "correct_answer", "evidence", "b_share", "subject", "verify_truth", "label_type", "attr_class"):
                if field in item:
                    row[field] = item[field]
            rows.append(row)
        if rows:
            (OUT / f"{family}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        reasons = ", ".join(f"{n} {reason}" for reason, n in rejected.items())
        print(f"| {family} | {len(items)} | {len(rows)} | {sum(rejected.values())} | {reasons} |")


if __name__ == "__main__":
    main(sys.argv[1])
