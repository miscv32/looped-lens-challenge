"""Fit a tuned lens or a J-lens (names starting with jlens-) on NDIF."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory

MODEL = "thinkingmachines/Inkling-2-Mini"
DATASET = "NeelNanda/pile-10k"
REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
JLENS_VISITS = {
    "jlens-first-pass": [0, 3, 6, 9, 12, 15, 16, 43, 44, 47],
    "jlens-diverse-100": [17, 23, 29, 30, 33, 36, 38, 40, 41, 42],
    "jpp-wide": [6, 12, 17, 23, 29, 33, 35, 38, 41, 44],
    "jpp-lens": [43, 44, 45, 46, 47],
    "jlens-v4": [41, 42, 43, 44, 45],
    "jlens-v5": [32, 36, 40, 44, 45],
    "jlens-v6": [17, 29, 41, 44, 45],
    "jlens-v7": [43, 44, 45, 46, 47],
    "jlens-v7-fast": [43, 44, 45, 46, 47],
}
OUT = Path(__file__).resolve().parent / "output"


def windows(tokenizer, steps, validation, length, seed):
    """Shuffle documents and pack each split independently."""
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    path = hf_hub_download(DATASET, "data/train-00000-of-00001-4746b8785c874cc7.parquet",
                           repo_type="dataset", revision=REVISION)
    documents = {}
    for text in pq.read_table(path, columns=["text"])["text"].to_pylist():
        key = " ".join(text.lower().split())
        if key:
            documents.setdefault(key, text)
    texts = list(documents.values())
    rng.shuffle(texts)
    cut = len(texts) // 10
    rows = []
    for split, count, sources in (("train", steps, texts[cut:]),
                                  ("validation", validation, texts[:cut])):
        if not count:
            continue
        stream = []
        for text in sources:
            stream.extend(tokenizer.encode(text, add_special_tokens=False))
            stream.append(tokenizer.eos_token_id)
            if len(stream) >= count * length:
                break
        else:
            raise ValueError(f"Too few Pile {split} tokens")
        rows.append(torch.tensor(stream[:count * length], dtype=torch.int32).reshape(count, length))
    return torch.cat(rows)


def fit(model, tokens, addresses, steps, lr, remote=True):
    import nnsight
    import torch

    with model.session(remote=remote):
        params = []
        history = []
        for step, row in enumerate(tokens):
            ids = row.long().unsqueeze(0)
            with torch.no_grad():
                with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                    states = []
                    for layer, run in addresses:
                        for _ in tracer.iter[run]:
                            h = model.model.language_model.layers[layer].inputs[0][0]
                            states.append(h.detach().clone())
                    teacher = model.output.logits.detach()
            with torch.enable_grad():
                if step == 0:
                    for state in states:
                        width = state.shape[-1]
                        params.append(torch.zeros(width, width, dtype=torch.float32, device=state.device, requires_grad=True))
                        params.append(torch.zeros(width, dtype=torch.float32, device=state.device, requires_grad=True))
                    optimizers = [
                        torch.optim.SGD(params[j:j+2], lr=lr, momentum=0.9,
                                        nesterov=True, weight_decay=1e-3)
                        for j in range(0, len(params), 2)
                    ]
                losses = []
                for i, state in enumerate(states):
                    weight, bias = params[2*i:2*i+2]
                    # Limit vocabulary-sized tensors without changing the context or update.
                    for tune in ([True] if step < steps else [True, False]):
                        total = 0.0
                        for start in range(0, row.numel(), 128):
                            x = state[:, start:start+128]
                            if tune:
                                x = x.float() + torch.nn.functional.linear(x.float(), weight, bias)
                            hidden = model.model.language_model.norm(x.to(state.dtype))
                            logits = model.logit_softcap(model.lm_head(hidden).float())
                            student = logits.log_softmax(-1)
                            target = teacher[:, start:start+128].to(student.device).float().log_softmax(-1)
                            loss = torch.nn.functional.kl_div(
                                student, target, log_target=True, reduction="sum"
                            ) / row.numel()
                            total += loss.detach().item()
                            if step < steps:
                                loss.backward()
                            del loss, student, logits, target, hidden, x
                        losses.append(total)
                        if step < steps:
                            torch.nn.utils.clip_grad_norm_([weight, bias], 1.0)
                            optimizer = optimizers[i]
                            optimizer.param_groups[0]["lr"] = lr * (1 - step / steps)
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                history.append(losses)
        result = nnsight.save(([p.detach().cpu() for p in params], history))
    return result


def export_weights(visits, params):
    """Fold the identity into each correction for the existing benchmark."""
    weights = {}
    for i, visit in enumerate(visits):
        delta, bias = params[2*i:2*i+2]
        weight = delta.clone()
        weight.diagonal().add_(1)
        weights[f"{visit}.weight"] = weight
        weights[f"{visit}.bias"] = bias
    return weights


def main():
    parser = argparse.ArgumentParser(prog="train", description=__doc__, argument_default=argparse.SUPPRESS)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("name", nargs="?")
    action.add_argument("--dashboard", action="store_true", default=False, help="Open the local training dashboard")
    parser.add_argument("--source", help="Saved J-lens for jlens-bias or jlens-freq (default jlens-v3)")
    parser.add_argument("--visits", nargs="+", type=int, help="Override the named run’s default visits")
    parser.add_argument("--steps", type=int, help="Windows (tuned 144, jlens-v7 and jpp-lens 50, other J-lenses 8)")
    parser.add_argument("--length", type=int, help="Tokens per window (tuned 1024, J-lens 128)")
    parser.add_argument("--validation", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--dim-batch", type=int, help="J-lens output rows per backward pass (default 16)")
    parser.add_argument("--jobs", type=int, help="Concurrent J-lens sessions (J++ 2, others 1)")
    parser.add_argument("--windows-per-job", type=int, help="Checkpoint every N J-lens windows (J++ default 5)")
    parser.add_argument("--width", type=int, help="SFT hidden units (default 256)")
    args = parser.parse_args()
    if getattr(args, "name", None) in ("sft", "sft-quick", "sft-medium", "sft-large"):
        from experiments.tuned.sft import train
        settings = {k: v for k, v in vars(args).items() if k != "dashboard"}
        if settings.keys() - {"name", "steps", "seed", "lr", "width"}:
            parser.error("SFT supports --steps, --seed, --width and --lr")
        if any(settings.get(k, 1) <= 0 for k in ("steps", "width", "lr")):
            parser.error("steps, width and lr must be positive")
        if args.name == "sft-quick":
            settings.setdefault("steps", 150)
        return train(**settings)
    if hasattr(args, "width"):
        parser.error("--width requires an SFT preset")
    if (getattr(args, "name", None) or "").startswith("concept-"):
        from experiments.tuned.concept import NAMES
        if args.name not in NAMES or vars(args).keys() - {"name", "dashboard", "source"} or getattr(args, "source", None):
            parser.error("Use a named concept experiment with fixed settings")
        from experiments.tuned.concept import run
        return run(args.name)
    from experiments.patch import EXPERIMENTS
    if getattr(args, "name", None) in EXPERIMENTS:
        if vars(args).keys() - {"name", "dashboard"}:
            parser.error(f"{args.name} uses fixed settings")
        from experiments.patch.offline import train
        return train(args.name)
    if getattr(args, "name", None) in ("patch-probe", "patch-pilot", "patch-zero"):
        if vars(args).keys() - {"name", "dashboard"}:
            parser.error(f"{args.name} uses fixed settings")
        from experiments.patch.probe import run
        run(pilot=args.name == "patch-pilot", zero=args.name == "patch-zero")
        return
    if getattr(args, "name", None) == "task-probe":
        if vars(args).keys() - {"name", "dashboard"}:
            parser.error("task-probe uses fixed settings")
        from experiments.router.probe import run
        from experiments.tuned.dashboard import build
        run()
        build(OUT)
        return
    from experiments.tuned.calibrate import FREQ, TRAIN_NAMES, calibrate, source_folder
    if getattr(args, "name", None) == "franken-lens":
        print("Franken-lens uses jpp-benchmark-dev weights.")
        args.name = "jpp-benchmark-dev"
    if getattr(args, "name", None) in ("jpp-mixed-dev", "jpp-benchmark-dev"):
        if vars(args).keys() - {"name", "dashboard"}:
            parser.error(f"{args.name} inherits settings from jpp-lens")
        from experiments.tuned.jpp import fit_mixed
        try:
            fit_mixed(OUT / args.name)
        except FileNotFoundError as exc:
            parser.error(f"Missing file: {exc.filename}")
        return
    if getattr(args, "name", None) in FREQ:
        parser.error("Use ./train jlens-freq once for all percentages")
    if getattr(args, "name", None) in TRAIN_NAMES:
        if vars(args).keys() - {"name", "source", "dashboard"}:
            parser.error("Corrections inherit all settings from --source")
        try:
            calibrate(source_folder(OUT, getattr(args, "source", "jlens-v3")), args.name)
        except ValueError as exc:
            parser.error(str(exc))
        return
    if hasattr(args, "source"):
        parser.error("--source requires jlens-bias or jlens-freq")
    vars(args).setdefault("seed", 0)
    jobs = vars(args).pop("jobs", None)
    size = vars(args).pop("windows_per_job", None)
    from experiments.tuned.dashboard import build
    if args.dashboard:
        from experiments.benchmark.dashboard import open_dashboard
        open_dashboard(build(OUT))
        return
    del args.dashboard  # Keep the saved training configuration compatible.
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", args.name):
        parser.error("Use a short run name starting with a letter or digit")
    visits = vars(args).setdefault("visits", JLENS_VISITS.get(args.name, [43, 44, 45, 46, 47]))
    if visits != sorted(set(visits)) or visits[0] < 0 or visits[-1] > 47 or len(visits) > 10:
        parser.error("Give 1 to 10 distinct visits in ascending order from 0 to 47")
    if args.name == "jpp-wide":
        vars(args).setdefault("steps", 4)
        vars(args).setdefault("dim_batch", 4)
        jobs = 1 if jobs is None else jobs
        size = 1 if size is None else size
    jpp = args.name in ("jpp-lens", "jpp-wide")
    if jpp and visits != JLENS_VISITS[args.name]:
        parser.error(f"{args.name} uses visits {JLENS_VISITS[args.name]}")
    jacobian = jpp or args.name == "jlens" or args.name.startswith("jlens-")
    if jpp:
        jobs = 2 if jobs is None else jobs
        size = 5 if size is None else size
    if jobs is not None or size is not None:
        if not jacobian or any(v is not None and v < 1 for v in (jobs, size)):
            parser.error("--jobs and --windows-per-job require a J-lens and positive integers")
        jobs = jobs or 1
        size = size or 1
    if args.name in ("jlens-v7", "jlens-v7-fast"):
        args.same_position = True
    defaults = (dict(steps=50 if jpp or args.name == "jlens-v7" else 8, length=128, dim_batch=16) if jacobian else
                dict(steps=144, length=1024, validation=12, lr=0.1))
    for key, value in defaults.items():
        vars(args).setdefault(key, value)
    validation = getattr(args, "validation", 0)
    if jacobian:
        if hasattr(args, "validation") or hasattr(args, "lr"):
            parser.error("--validation and --lr only apply to tuned lenses")
        if args.steps < 1 or args.length < 18 or not 1 <= args.dim_batch <= 2304:
            parser.error("J-lens needs positive steps, length >= 18 and dim-batch in 1..2304")
    else:
        if hasattr(args, "dim_batch"):
            parser.error("--dim-batch requires a jlens- run name")
        if min(args.steps, args.length, validation) < 1 or not 0 < args.lr < float("inf"):
            parser.error("Use positive counts and a positive finite learning rate")
    if jpp and args.steps * (args.length - 17) < 8:
        parser.error("jpp-lens needs at least eight source positions")
    count = args.steps + validation
    if min(count, size or count) * args.length > 180000:
        parser.error("Reduce the token count to fit one NDIF request")
    folder = OUT / args.name
    report = folder / "run.json"
    if report.exists():
        saved = json.loads(report.read_text())
        if saved["args"] != vars(args) and len(sys.argv) > 2:
            parser.error("This name already has different settings")
        if not jacobian:
            build(OUT)
        print(saved.get("validation", "Saved J-lens"), folder)
        return

    import nnsight
    import torch
    from safetensors.torch import save_file
    from runner.lens import visit_address

    model = nnsight.TransformersModel(MODEL, task="image-text-to-text")
    addresses = [visit_address(model.config.text_config, v) for v in visits]
    tokens = windows(model.tokenizer, args.steps, validation, args.length, args.seed)
    print(f"{args.name} · visits {visits} · {args.steps * args.length} training tokens on NDIF")
    data = dict(args=vars(args), model=MODEL, dataset=DATASET, revision=REVISION,
                tokens_sha256=hashlib.sha256(tokens.numpy().tobytes()).hexdigest())
    if jacobian:
        from experiments.tuned.jlens import fit_jlens
        if jpp:
            from experiments.tuned.jpp import fit_jpp
            matrices, data["jpp"] = fit_jpp(model, tokens, addresses, OUT, data, size, jobs)
            data.update(windows_per_job=size, jobs=jobs)
        elif size is None:
            matrices = fit_jlens(model, tokens, addresses, args.dim_batch, getattr(args, "same_position", False))
        else:
            from experiments.tuned.jobs import fit_jobs
            matrices = fit_jobs(OUT, data, tokens, addresses, size, jobs)
            data.update(windows_per_job=size, jobs=jobs)
        weights = {}
        for visit, matrix in zip(visits, matrices, strict=True):
            if not torch.isfinite(matrix).all():
                raise ValueError(f"Nonfinite Jacobian at visit {visit}")
            weights[f"{visit}.weight"] = matrix
            weights[f"{visit}.bias"] = matrix.new_zeros(matrix.shape[0])
        data.update(lens="j_lens")
    else:
        params, history = fit(model, tokens, addresses, args.steps, args.lr)
        weights = export_weights(visits, params)
        valid = torch.tensor(history[args.steps:]).reshape(args.validation, len(visits), 2).mean(0)
        metrics = {v: dict(zip(("tuned_kl", "logit_kl"), values)) for v, values in zip(visits, valid.tolist())}
        data.update(validation=metrics, history=history,
                    optimizer="Nesterov SGD, momentum 0.9, linear decay, clip 1, weight decay 0.001 on correction and bias")
    payload = json.dumps(data, indent=2, allow_nan=False)
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        staged = Path(tmp)
        save_file(weights, staged / "lens.safetensors")
        (staged / "run.json").write_text(payload)
        staged.rename(folder)
    if not jacobian:
        build(OUT)
        print(metrics)
    print(folder)


if __name__ == "__main__":
    main()
