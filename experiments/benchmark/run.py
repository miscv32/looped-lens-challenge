"""Run a named local evaluation using cached states and NDIF lens calls."""
import argparse
import asyncio
from contextlib import redirect_stderr, redirect_stdout
import json
import re
import shutil
import sys
import time
from pathlib import Path

from experiments.benchmark import adaptive, franken
from experiments.benchmark.tuned import (calibrated_decode, decode, distinct_tokens,
                                         load_training, translate)
from experiments.tuned.calibrate import CORRECTIONS, FREQ, load_calibration, source_folder
from experiments.tuned.run import JLENS_VISITS, OUT as TRAINING

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "output"
DEDUP_SOURCES = {"jlens-v3": "jlens-v2", "jlens-v1-dedup": "jlens-v1"}
BIAS_BASES = {"jlens-v3-token-bias": "jlens-v3",
              "jlens-diverse-100-token-bias": "jlens-diverse-100",
              "jpp-benchmark-dev-token-bias": "jpp-benchmark-dev"}
JPP_MEAN = "jpp-frequency-weighted"
JPP_VARIANTS = ("jlens-wide-control", "jpp-wide", "jpp-lens", JPP_MEAN, "jpp-mixed-dev", "jpp-benchmark-dev")
LATE_DEDUP = "logit-lens-late-dedup"
PRESETS = {
    "logit-lens-uniform-attn": "uniform_attn",
    "logit-lens-mean-residual-attn": "mean_residual_attn",
}


def snapshot(entry, preset):
    entry.mkdir()
    shutil.copy2(HERE / "residual_lenses.py", entry)
    (entry / "submission.yaml").write_text(
        f"lens: residual_lenses.{PRESETS[preset]}\n"
        "layers: [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]\n"
    )


def layout(visits, config):
    """Send each required state once, including block boundaries outside visits."""
    import torch
    from experiments.activations.loader import blocks
    from runner.lens import visit_address

    prior = {v: blocks(torch.arange(48), v).tolist() for v in visits}
    columns = sorted(set(visits).union(*prior.values()))
    plan = [(v, visit_address(config, v)[0], columns.index(v),
             [columns.index(b) for b in prior[v]]) for v in visits]
    return columns, plan


def project(model, lens, states, plan):
    import nnsight
    import torch

    with model.session(remote=True):
        best = []
        for row in states:
            per_visit = []
            for visit, physical, index, previous in plan:
                device = model.model.language_model.layers[physical].device
                h = row[index].to(device)
                prior = row[previous].to(device)
                result = lens(model, h, prior, visit)
                per_visit.append(torch.as_tensor(result).flatten()[:10].cpu())
            best.append(per_visit)
        nnsight.save(best)
    return best


def evaluate(folder, log, training=None, *, experiment=None, practice=False):
    import nnsight
    import torch
    from transformers import AutoTokenizer
    from experiments.activations.loader import Activations, DATA
    from experiments.benchmark.validate import benchmark_rows, check_inputs, validate
    from experiments.dataset.score_eval import score
    from runner.lens import load_entry, load_lens, token_strings

    experiment = experiment or folder.name
    variant = experiment if experiment in adaptive.ALL_VARIANTS else None
    hybrid = experiment == franken.NAME
    if variant or hybrid:
        experiment = adaptive.BASE
    biased = experiment in BIAS_BASES
    experiment = BIAS_BASES.get(experiment, experiment)
    late = experiment == LATE_DEDUP
    dedup = late or experiment in JLENS_VISITS or experiment in DEDUP_SOURCES
    dedup = dedup or experiment in CORRECTIONS or experiment in JPP_VARIANTS
    alpha = FREQ.get(experiment)
    start = time.monotonic()
    if training is not None:
        data, weights, digest = training
        dedup = dedup or data.get("decoder") == "jlens-v3"
        name, visits = data.get("lens", "tuned_lens"), data["args"]["visits"]
        if experiment in CORRECTIONS:
            stats = load_calibration(TRAINING / data["args"]["name"], data, digest,
                                     "jlens-freq" if alpha else "jlens-bias")
            if alpha is None:
                weights = {**weights, **{f"{v}.bias": stats[f"{v}.bias"] for v in visits}}
            else:
                baselines = [stats[f"{v}.baseline"] for v in visits]
    elif late:
        name, visits = "lenses.logit_lens", list(range(43, 48))
    else:
        entry = folder / "submission"
        name, visits = load_entry(entry / "submission.yaml")
        sys.path.insert(0, str(entry))
        lens = load_lens(name)
        nnsight.register(sys.modules[name.rpartition(".")[0]])
    if practice:
        metadata = json.loads((DATA / "metadata.json").read_text())
    else:
        questions = check_inputs()
        cache = Activations()
        metadata = cache.metadata
        assert cache.h.shape == (len(questions), 48, 2304) and cache.h.dtype == torch.bfloat16
        indices = benchmark_rows(questions)
        questions = [questions[i] for i in indices]
        hidden = cache.h[indices]
    repo = metadata["model"]
    if training is not None and data["model"] != repo:
        raise ValueError("Training model does not match the activation cache")
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=metadata["revision"])
    model = nnsight.TransformersModel(repo, task="image-text-to-text")
    if practice:
        from experiments.benchmark.practice import DATASET, practice_states
        with redirect_stdout(log):
            questions, hidden = practice_states(model, metadata)
    if hybrid:
        if visits != list(range(43, 48)):
            raise ValueError("Franken-lens requires visits 43–47")
        codes = franken.vocabulary(tokenizer, model.config.text_config.unpadded_vocab_size)
    elif variant:
        codes = adaptive.vocabulary(repo, metadata["revision"], model.config.text_config.unpadded_vocab_size,
                                    OUT / ".adaptive", pile=variant in adaptive.SWEEP)
    elif experiment in JPP_VARIANTS:
        from experiments.tuned.jpp import semantic_mask
        keep = semantic_mask(tokenizer, model.config.text_config.unpadded_vocab_size)
    if biased:
        from experiments.benchmark.token_bias import token_bias
        bias = token_bias(tokenizer, model.config.text_config.unpadded_vocab_size)
    if late or training is not None:
        translated = hidden[:, visits] if late else translate(hidden, visits, weights)
        batch_size = 96 if alpha else (128 if experiment in JPP_VARIANTS else 200) // len(visits)
        if hybrid:
            batch_size = 20  # Six states per question plus vocabulary flags.
        if biased:
            # Leave space for the int8 bias and optional J++ boolean mask.
            batch_size = 100 // len(visits)
    else:
        columns, plan = layout(visits, model.config.text_config)
        batch_size = 200 // len(columns)
    print(f"{name}  visits {visits}  ·  {len(questions)} questions on NDIF")
    path = folder / ("practice.jsonl" if practice else "readouts.jsonl")
    with path.open("w") as file:
        for i in range(0, len(questions), batch_size):
            batch = questions[i:i + batch_size]
            with redirect_stdout(log):
                if hybrid:
                    best = franken.decode(model, translated[i:i + len(batch)], hidden[i:i + len(batch), 44], codes)
                elif variant:
                    best = adaptive.decode_variant(model, translated[i:i + len(batch)].clone(),
                                                   codes, variant, OUT / ".adaptive", metadata["revision"])
                elif biased:
                    best = decode(model, translated[i:i + len(batch)].clone(), k=30,
                                  keep=keep if experiment in JPP_VARIANTS else None, bias=bias)
                elif alpha:
                    best = calibrated_decode(model, translated[i:i + len(batch)], baselines, alpha)
                elif experiment in JPP_VARIANTS:
                    best = decode(model, translated[i:i + len(batch)].clone(), k=30, keep=keep)
                elif late or training is not None:
                    best = decode(model, translated[i:i + len(batch)].clone(),
                                  k=30 if dedup else 10, softcap=not late)
                else:
                    states = hidden[i:i + len(batch)][:, columns].contiguous()
                    best = project(model, lens, states, plan)
            for uid, rows in zip(batch, best, strict=True):
                if hybrid:
                    readouts = franken.combine([distinct_tokens(token_strings(tokenizer, ids.tolist()))
                                                for ids in rows])
                else:
                    readouts = [dict(layer=v, tokens=token_strings(tokenizer, ids.tolist()))
                                for v, ids in zip(visits, rows, strict=True)]
                    if dedup:
                        for readout in readouts:
                            readout["tokens"] = distinct_tokens(readout["tokens"])
                print(json.dumps(dict(id=uid, readouts=readouts), ensure_ascii=False), file=file)
            file.flush()
            print(f"{i + len(batch)}/{len(questions)}  {time.monotonic() - start:.1f}s")
    validate(path, questions, visits)
    if practice:
        return asyncio.run(score(path, dataset=DATASET, weighted=False))["overall"]
    card = asyncio.run(score(path))
    card["run"].update(experiment=folder.name, lens=name, visits=visits,
                       seconds=round(time.monotonic() - start, 1),
                       dataset_sha256=metadata["dataset_sha256"])
    if training is not None:
        card["run"].update(weights_sha256=digest, training=data["args"])
    if hybrid:
        card["run"].update(base=experiment, decoder=franken.NAME, numeric_visit=44)
    if variant:
        settings = adaptive.SETTINGS
        if variant in adaptive.SWEEP:
            settings = dict(adaptive.PILE_SETTINGS, alpha=adaptive.SWEEP[variant])
        card["run"].update(base=experiment, adaptive=settings)
    if biased:
        from experiments.benchmark.token_bias import RULES
        card["run"].update(base=experiment, token_bias=RULES)
    if experiment == "jpp-benchmark-dev":
        card["run"]["training_overlap"] = len(set(data["benchmark_ids"]).intersection(questions))
    if experiment in CORRECTIONS:
        card["run"].update(correction="mean_logits" if alpha else "bias", alpha=alpha)
    if experiment in JPP_VARIANTS:
        card["run"]["readout_filter"] = "unicode_alphanumeric"
    if dedup:
        card["run"].update(top_k=30, dedup="strip_lower_nonempty")
    return card


def save_card(target, card):
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(card, indent=2) + "\n")
    tmp.replace(target)


def report(card):
    run = card["run"]
    print(f"\n{run['experiment']}  ·  {run['lens']}  ·  {run['seconds']}s  ·  local exact match")
    if "training_overlap" in run:
        print(f"Scored subset includes {run['training_overlap']} weight-fitting questions.")
    print(f"{'Family':28} {'Units':>6} {'Weight':>7} {'Score':>8}")
    for family, item in sorted(card["families"].items(), key=lambda pair: pair[1]["score"]):
        print(f"{family:28} {item['n']:6} {item['weight']:7.2%} {item['score']:8.4f}")
    print("Dataset E fixed at 2% with 20% weight (skipped).")
    print(f"\nWeighted overall  {card['overall']['score']:.4f}")
    if "practice" in card:
        result = card["practice"]
        print(f"Practice          {result['passed']}/{result['n']}  ({result['score']:.2%}, separate)")


def main():
    parser = argparse.ArgumentParser(prog="benchmark", description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("experiment", nargs="?", help="Existing training run, preset, or saved benchmark")
    action.add_argument("--dashboard", action="store_true", help="Open the local dashboard in your browser")
    parser.add_argument("--source", help="Saved J-lens for bias or frequency correction")
    args = parser.parse_args()
    if args.source is not None and args.experiment not in CORRECTIONS:
        parser.error("--source requires jlens-bias or a jlens-freq percentage")
    if args.experiment in ("sft", "sft-quick", "sft-medium", "sft-large"):
        from experiments.benchmark.sft import run
        return run(args.experiment)
    if (getattr(args, "experiment", None) or "").startswith("concept-"):
        from experiments.tuned.concept import NAMES
        if args.experiment not in NAMES or vars(args).keys() - {"experiment", "dashboard", "source"} or getattr(args, "source", None):
            parser.error("Use a named concept experiment with fixed settings")
        from experiments.benchmark.concept import run
        return run(args.experiment)
    from experiments.patch import EXPERIMENTS
    if args.experiment in EXPERIMENTS:
        from experiments.benchmark.patch import run
        return run(args.experiment)
    if args.experiment == "patch-zero":
        from experiments.benchmark.patch import run
        return run()
    if args.experiment == "franken-coverage-clean-nolang":
        from experiments.benchmark.language import sweep
        return sweep(coverage=True, no_language=True)
    if args.experiment == "franken-coverage":
        from experiments.benchmark.language import sweep
        return sweep(skip_english=True, coverage=True)
    if args.experiment in ("franken-language", "franken-language-nonen"):
        from experiments.benchmark.language import sweep
        sweep(skip_english=args.experiment.endswith("-nonen"))
        return
    if args.dashboard:
        from experiments.benchmark.dashboard import open_dashboard
        open_dashboard()
        return
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}", args.experiment):
        parser.error("Use a letter or digit first, followed by letters, digits, dots, underscores or hyphens")
    if args.experiment == "jlens-freq":
        parser.error("Choose a percentage, for example ./benchmark jlens-freq-25")
    folder = OUT / args.experiment
    if re.fullmatch(r"jlens-v3-scale-[0-9]+-token-bias", args.experiment):
        BIAS_BASES[args.experiment] = args.experiment.removesuffix("-token-bias")
    base = BIAS_BASES.get(args.experiment, args.experiment)
    if args.experiment == franken.NAME or args.experiment in adaptive.ALL_VARIANTS:
        base = adaptive.BASE
    source = TRAINING / base
    if args.experiment in CORRECTIONS:
        try:
            source = source_folder(TRAINING, args.source if args.source is not None else "jlens-v3")
        except ValueError as exc:
            parser.error(str(exc))
        if args.source is not None and args.source != "jlens-v3":
            folder = OUT / f"{args.experiment}--{source.name}"
    target = folder / "score.json"
    if base in DEDUP_SOURCES and not source.exists():
        source = TRAINING / DEDUP_SOURCES[base]
    training = None
    if target.is_file():
        card = json.loads(target.read_text())
        if (args.experiment in CORRECTIONS or base != args.experiment) and (source / "lens.safetensors").is_file():
            import hashlib
            with (source / "lens.safetensors").open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if card["run"].get("weights_sha256") != digest:
                parser.error("Saved benchmark uses different weights. Check the original training run.")
        if source.exists() and card["run"].get("lens") not in ("tuned_lens", "j_lens"):
            parser.error("A different benchmark already uses this training name")
        print("Saved result.")
    else:
        if args.experiment == JPP_MEAN and not source.exists():
            from experiments.tuned.jpp import export_frequency_mean
            try:
                export_frequency_mean(source)
            except FileNotFoundError as exc:
                parser.error(f"Missing saved J++ data at {exc.filename}")
        if args.experiment == LATE_DEDUP:
            if source.exists():
                parser.error("Benchmark name reserved for the late logit lens")
        elif base in JPP_VARIANTS and not source.exists():
            parser.error(f"Run ./train {base} first")
        elif source.exists():
            if not all((source / file).is_file() for file in ("run.json", "lens.safetensors")):
                parser.error(f"Incomplete training run at {source}")
            training = load_training(source)
        elif base in DEDUP_SOURCES or args.experiment in CORRECTIONS:
            parser.error(f"Missing training weights at {source}")
        elif args.experiment not in PRESETS:
            parser.error(f"Unknown experiment '{args.experiment}'. Run train {args.experiment} first.")
        folder.mkdir(parents=True, exist_ok=True)
        if args.experiment in PRESETS and training is None and not (folder / "submission").exists():
            snapshot(folder / "submission", args.experiment)
        with (folder / "ndif.log").open("w") as log:
            with redirect_stderr(log):
                if args.experiment in CORRECTIONS:
                    card = evaluate(folder, log, training, experiment=args.experiment)
                else:
                    card = evaluate(folder, log, training)
        save_card(target, card)
    if "practice" not in card:
        if training is None and "weights_sha256" in card["run"]:
            if not (source / "lens.safetensors").is_file():
                parser.error(f"Practice needs the original weights at {source}")
            training = load_training(source)
            if training[2] != card["run"]["weights_sha256"]:
                parser.error("Practice requires the original benchmark weights")
        if training is None and base != LATE_DEDUP and not (folder / "submission/submission.yaml").exists():
            print("Practice unavailable for this archived run without its lens.")
        else:
            print("Running practice questions")
            with (folder / "practice.log").open("w") as log, redirect_stderr(log):
                card["practice"] = evaluate(folder, log, training, experiment=args.experiment,
                                            practice=True)
            save_card(target, card)
    report(card)
    from experiments.benchmark.dashboard import build
    build(OUT)
    print(folder.relative_to(ROOT))


if __name__ == "__main__":
    main()
