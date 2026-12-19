"""J++ for the looped core and final block of Inkling. See safety-research/jpp_lens."""
import random

import torch


def semantic_mask(tokenizer, size):
    keep = torch.zeros(size, dtype=torch.bool)
    for i in range(min(len(tokenizer), size)):
        keep[i] = any(c.isalnum() for c in tokenizer.decode([i]))
    return keep


def development(tokenizer, seed):
    """Two-hop lookups with a known single-token intermediate, independent of eval."""
    rng = random.Random(seed)
    words = "red blue green black white gold pink brown orange yellow purple gray".split()
    variants = {}
    for word in words:
        ids = [tokenizer.encode(prefix + word, add_special_tokens=False) for prefix in ("", " ")]
        variants[word] = [row[0] for row in ids if len(row) == 1]
    pool = [word for word in words if variants[word]]
    prompts, targets = [], []
    for _ in range(32):
        colors = rng.sample(pool, 4)
        animals = rng.sample(["cat", "dog", "bird", "fish"], 4)
        keys = ["A", "B", "C", "D"]
        facts = [f"{k} maps to {c}." for k, c in zip(keys, colors)]
        facts += [f"{c} maps to {a}." for c, a in zip(colors, animals)]
        rng.shuffle(facts)
        i = rng.randrange(4)
        prompt = " ".join(facts) + f" Starting at {keys[i]}, follow two mappings. The animal is"
        prompts.append(tokenizer.encode(prompt, add_special_tokens=False))
        ids = variants[colors[i]]
        targets.append([ids[0], ids[-1]])
    return prompts, torch.tensor(targets)


def cluster(states, seed):
    """One label per window and source position, independently per visit."""
    x = torch.nn.functional.normalize(states.flatten(0, 1).float())
    x -= x.mean(0)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        _, _, basis = torch.pca_lowrank(x, q=min(64, *x.shape), center=False)
        x = x @ basis
        centers = x[torch.randperm(len(x))[:8]]
    previous = None
    for _ in range(100):
        distances = torch.cdist(x, centers)
        nearest, labels = distances.min(1)
        counts = labels.bincount(minlength=8)
        # Reseed empty clusters from the worst represented points.
        for empty in (counts == 0).nonzero().flatten():
            donor = nearest.masked_fill(counts[labels] <= 1, -1).argmax()
            counts[labels[donor]] -= 1
            labels[donor] = empty
            counts[empty] += 1
        if previous is not None and torch.equal(previous, labels):
            break
        centers = torch.zeros_like(centers).index_add_(0, labels, x) / counts[:, None]
        previous = labels
    return labels.view(states.shape[:2])


def norm_rule(module, inputs, output):
    # Cancel the derivative of 1/rms without needing access to the norm gain.
    x = inputs[0].float()
    eps = getattr(module, "variance_epsilon", getattr(module, "eps", 1e-6))
    rms = (x.square().mean(-1, keepdim=True) + eps).sqrt()
    correction = (rms - rms.detach()) / rms.detach()
    return output + (output.detach().float() * correction).to(output.dtype)


def product_rule(module, inputs, output):
    gate, up = inputs
    gate = gate.float()
    product = module.gate_softcap(gate) * gate.detach().sigmoid() * module.up_softcap(up.float())
    return output.detach() + ((product - product.detach()) * 0.5).to(output.dtype)


def edit_norm(norm):
    norm.output = norm_rule(norm, (norm.input,), norm.output)


def edit_experts(experts, tracer, run=0, index=0):
    # Grouped execution handles every routed row at once. Eager execution
    # visits the same activation once per active expert.
    for _ in tracer.iter[run]:
        remaining = experts.inputs[0][1].numel()
    activation = experts.act_fn
    while remaining > 0:
        for _ in tracer.iter[index]:
            inputs = activation.inputs[0]
            rows = inputs[0].numel() // inputs[0].shape[-1]
            if not 0 < rows <= remaining:
                raise RuntimeError(f"Unexpected SwiGLU batch of {rows} rows with {remaining} remaining")
            activation.output = product_rule(activation, inputs, activation.output)
            remaining -= rows
        index += 1
    return index


def edit_block(block, tracer, run, index):
    with_shared_norm = hasattr(block, "input_layernorm")
    for _ in tracer.iter[run]:
        edit_norm(block.attention_input.norm)
        if not with_shared_norm:
            edit_norm(block.q_input_layernorm)
            edit_norm(block.k_input_layernorm)
            edit_norm(block.v_input_layernorm)
    if with_shared_norm:
        # Q/K/V share one input on pass one and get separate messages later.
        first = 0 if run == 0 else 1 + (run-1)*3
        for _ in tracer.iter[first:first + (3 if run else 1)]:
            edit_norm(block.input_layernorm)
    for _ in tracer.iter[run]:
        edit_norm(block.mlp_input.norm)
        edit_norm(block.post_attention_layernorm)
    return edit_experts(block.mlp.experts, tracer, run, index)


def downstream(addresses):
    # Include intervening blocks in the gradient rules even if not read.
    path = [(i, r) for r in range(3) for i in range(6, 18)]
    path.extend((i, 0) for i in range(18, 24))
    path = path[path.index(addresses[0]):]
    if [a for a in path if a in addresses] != addresses:
        raise ValueError("Invalid J++ visit order")
    return path


def margins(logits, targets, keep):
    spread = logits.detach().std(-1).clamp_min(1e-8)
    threshold = logits.masked_fill(~keep, -torch.inf).topk(10).values[:, -1]
    return (logits.gather(1, targets).amax(1) - threshold) / spread


def condense(logits, targets, keep):
    """Search signed unit vectors using the reference smooth recall@10 objective."""
    scores = torch.stack([(margins(row, targets, keep) >= 0).float().mean() for row in logits])
    order = scores.argsort(descending=True, stable=True)
    best = None
    for n in (8, 1, 3):
        w = torch.zeros_like(scores)
        w[order[:n]] = n ** -0.5
        optimizer = torch.optim.Adam([w.requires_grad_()], lr=0.05)
        for step in range(201):
            unit = torch.nn.functional.normalize(w, dim=0)
            combined = (unit @ logits.flatten(1)).view(logits.shape[1:])
            margin = margins(combined, targets, keep)
            smooth = (margin / 0.1).sigmoid().mean()
            if step % 5 == 0:
                score = (int((margin >= 0).sum()), smooth.detach().item())
                if best is None or score > best:
                    best, chosen = score, unit.detach().clone()
            if step < 200:
                optimizer.zero_grad()
                (-smooth).backward()
                optimizer.step()
    return chosen


def development_states(model, prompts, addresses):
    import nnsight

    with model.session(remote=True):
        language = model.model.language_model
        dev = []
        with torch.no_grad():
            for prompt in prompts:
                ids = torch.tensor([prompt])
                with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                                 logits_to_keep=1, use_cache=False) as tracer:
                    states = []
                    for layer, run in addresses:
                        for _ in tracer.iter[run]:
                            states.append(language.layers[layer].input[0, -1].cpu().clone())
                    dev.append(torch.stack(states))
        result = nnsight.save(torch.stack(dev))
    return result


def expert_logits(model, states):
    import nnsight

    with model.session(remote=True):
        with torch.no_grad():
            norm = model.model.language_model.norm
            x = states.to(norm.device)
            # Undo RMS scaling so expert logits are linear in the mixing weights.
            rms = (x.float().square().mean(-1, keepdim=True) + norm.variance_epsilon).sqrt()
            logits = model.lm_head(norm(x)).float()
            result = nnsight.save((logits * rms.to(logits.device)).cpu())
    return result


def remote_sums(repo, rows, addresses, batch, labels, lower=0, upper=None):
    import nnsight

    model = nnsight.TransformersModel(repo, task="image-text-to-text")
    tokens = torch.from_numpy(rows)
    labels = torch.from_numpy(labels)
    first, end = 16, tokens.shape[1] - 1
    path = downstream(addresses)
    nnsight.register(__name__)
    with model.session(remote=True):
        language = model.model.language_model
        sums = []
        for step, row in enumerate(tokens):
            ids = row.long().repeat(batch, 1)
            completed = []
            with torch.enable_grad():
                with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                                 logits_to_keep=1, use_cache=False) as tracer:
                    sources = []
                    offsets = {}
                    for layer, run in path:
                        block = language.layers[layer]
                        if (layer, run) in addresses:
                            for _ in tracer.iter[run]:
                                h = block.input
                                delta = torch.zeros_like(h, requires_grad=True)
                                block.input = h + delta
                                sources.append(delta)
                        offsets[layer] = edit_block(block, tracer, run, offsets.get(layer, 0))
                    edit_norm(language.final_input.norm)
                    total = language.norm.input[:, first:end].float().sum(1)
                    width = total.shape[-1]
                    limit = width if upper is None else upper
                    membership = []
                    for i, source in enumerate(sources):
                        if step == 0:
                            sums.append(torch.zeros(8, limit-lower, width, device=source.device, dtype=torch.float32))
                        membership.append(torch.nn.functional.one_hot(
                            labels[i, step].long(), 8).to(source.device, dtype=torch.float32))
                    for start in range(lower, limit, batch):
                        stop = min(start + batch, limit)
                        total[:, start:stop].diagonal().sum().backward(retain_graph=stop < limit)
                        for acc, source, mask in zip(sums, sources, membership):
                            grad = source.grad[:stop-start, first:end].float()
                            acc[:, start-lower:stop-lower].add_((mask.T @ grad).transpose(0, 1))
                            source.grad = None
                    completed.append(step)
            if not completed:
                raise RuntimeError(f"Incomplete J++ trace at window {step + 1}; check the Inkling module calls")
            print(f"J++ window {step + 1}/{len(tokens)}")
        result = nnsight.save([acc.cpu() for acc in sums])
    return result


def save_shard(path, data, rows, addresses, labels, lower, upper, width):
    from experiments.tuned.calibrate import write_cache

    torch.set_num_threads(1)
    print(f"Starting {path.stem}", flush=True)
    values = remote_sums(data["model"], rows, addresses, data["args"]["dim_batch"], labels, lower, upper)
    tensors = {}
    for visit, value in zip(data["args"]["visits"], values, strict=True):
        if value.shape != (8, upper-lower, width) or not torch.isfinite(value).all():
            raise ValueError(f"Bad J++ shard at {visit}")
        tensors[str(visit)] = value
    write_cache(path, tensors, {})
    print(f"Saved {path.stem}", flush=True)


def sharded_parts(folder, data, tokens, addresses, labels, size, jobs, width):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from collections import deque

    parts = []
    step = data["args"]["dim_batch"]
    chunk = max(1, 576 // step) * step
    pending = deque()
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        for start in range(0, len(tokens), size):
            for lower in range(0, width, chunk):
                upper = min(lower + chunk, width)
                stop = min(start + size, len(tokens))
                path = folder / f"part-{start}-{stop}-{lower}-{upper}.safetensors"
                parts.append((path, lower, upper))
                if not path.exists():
                    if len(pending) >= jobs:
                        pending.popleft().result()
                    pending.append(pool.submit(save_shard, path, data, tokens[start:stop].numpy().copy(),
                                               addresses, labels[:, start:stop].numpy().copy(), lower, upper, width))
        for future in pending:
            future.result()
    return parts


def merge_visit(parts, visit, counts, width):
    from safetensors import safe_open

    sums = torch.zeros(8, width, width)
    for path, start, stop in parts:
        with safe_open(path, framework="pt") as file:
            value = file.get_tensor(str(visit))
            if value.shape[1] == width:
                sums.add_(value)
            else:
                sums[:, start:stop].add_(value)
    # An expert may have no members in a particular job. Normalize only globally.
    return sums.div_(counts[:, None, None])


def fit_jpp(model, tokens, addresses, root, data, size, jobs):
    from experiments.tuned.calibrate import collect, read_cache, write_cache
    from experiments.tuned.jobs import checkpoint_folder, run_parts

    seed = data["args"]["seed"]
    visits = data["args"]["visits"]
    folder = checkpoint_folder(root, data)
    routing = folder / "routing.safetensors"
    labels = read_cache(routing, {}).get("labels")
    if labels is None:
        print("Clustering J++ source positions", flush=True)
        states = torch.cat([collect(model, chunk.clone(), addresses, 16, tokens.shape[1] - 1)
                            for chunk in tokens.split(max(1, 6400 // tokens.shape[1]))])
        labels = torch.stack([cluster(states[:, i], seed + i) for i in range(len(visits))]).byte()
        del states
        write_cache(routing, {"labels": labels}, {})
    counts = torch.stack([row.long().flatten().bincount(minlength=8) for row in labels])
    width = model.config.text_config.hidden_size
    if data["args"]["name"] == "jpp-wide":
        parts = sharded_parts(folder, data, tokens, addresses, labels, size, jobs, width)
    else:
        parts = run_parts(folder, data, tokens, addresses, size, jobs, width, remote_sums, labels)
    prompts, targets = development(model.tokenizer, seed)
    return mix_saved(model, addresses, visits, parts, counts, width, folder, size, prompts, targets)


def mix_saved(model, addresses, visits, parts, counts, width, folder, size, prompts, targets, dev=None):
    from experiments.tuned.calibrate import read_cache, write_cache

    keep = semantic_mask(model.tokenizer, model.config.text_config.unpadded_vocab_size)
    if dev is None:
        dev = torch.cat([development_states(model, prompts[j:j+32], addresses)
                         for j in range(0, len(prompts), 32)])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    matrices, coefficients = [], []
    for i, visit in enumerate(visits):
        print(f"Combining J++ experts for visit {visit}", flush=True)
        experts = merge_visit(parts, visit, counts[i], width)
        cache = folder / f"mix-{size}-{visit}.safetensors"
        weights = read_cache(cache, {}).get("weights")
        if weights is None:
            transported = (dev[:, i].float() @ experts.transpose(1, 2)).to(dev.dtype)
            # 8 experts x 16 prompts x 2304 BF16 values fits one NDIF request.
            logits = torch.cat([expert_logits(model, chunk.clone())
                                for chunk in transported.split(16, dim=1)], dim=1)
            weights = condense(logits.to(device), targets.to(device), keep.to(device)).cpu()
            del logits
            if not torch.isfinite(weights).all():
                raise ValueError(f"Invalid mixing weights at visit {visit}")
            write_cache(cache, {"weights": weights}, {})
        matrices.append((weights @ experts.flatten(1)).view(width, width))
        coefficients.append(weights.tolist())
    return matrices, dict(counts=counts.tolist(), coefficients=coefficients)


def saved_parts(root):
    import json
    from experiments.tuned.jobs import checkpoint_folder

    data = json.loads((root / "jpp-lens" / "run.json").read_text())
    args = data["args"]
    config = {k: data[k] for k in ("args", "model", "dataset", "revision", "tokens_sha256")}
    folder = checkpoint_folder(root, config)
    size, steps = data["windows_per_job"], args["steps"]
    parts = []
    for start in range(0, steps, size):
        path = folder / f"windows-{start}-{min(start + size, steps)}.safetensors"
        path.stat()
        parts.append((path, start, min(start + size, steps)))
    return data, folder, parts


def export_frequency_mean(destination):
    """Average raw J++ sums, equivalent to weighting expert means by counts."""
    from safetensors import safe_open

    data, _, parts = saved_parts(destination.parent)
    args = data["args"]
    weights = {}
    for path, _, _ in parts:
        with safe_open(path, framework="pt") as part:
            for visit in args["visits"]:
                total = part.get_tensor(str(visit)).sum(0)
                key = f"{visit}.weight"
                if key in weights:
                    weights[key].add_(total)
                else:
                    weights[key] = total

    counts = data["jpp"]["counts"]
    for visit, row in zip(args["visits"], counts, strict=True):
        matrix = weights[f"{visit}.weight"].div_(sum(row))
        weights[f"{visit}.bias"] = matrix.new_zeros(matrix.shape[0])
    data["jpp"]["coefficients"] = [[n / sum(row) for n in row] for row in counts]
    save_variant(destination, data, weights)


def save_variant(destination, data, weights):
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from safetensors.torch import save_file

    root = destination.parent
    data["source"] = data["args"]["name"]
    data["args"]["name"] = destination.name
    with TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp)
        save_file(weights, staged / "lens.safetensors")
        (staged / "run.json").write_text(json.dumps(data, indent=2))
        staged.rename(destination)


def fit_mixed(destination):
    import hashlib
    import nnsight
    from runner.lens import visit_address
    from experiments.tuned.mixed_dev import mixed_development

    if (destination / "run.json").exists():
        print("Saved result.", destination)
        return
    data, folder, parts = saved_parts(destination.parent)
    model = nnsight.TransformersModel(data["model"], task="image-text-to-text")
    config = model.config.text_config
    visits = data["args"]["visits"]
    addresses = [visit_address(config, v) for v in visits]
    seed = data["args"]["seed"]
    states = None
    if destination.name == "jpp-benchmark-dev":
        from experiments.tuned.benchmark_dev import benchmark_development
        prompts, targets, families, states, state_hash = benchmark_development(
            model.tokenizer, seed, visits, data["model"])
        data["benchmark_ids"] = prompts
        data["activation_sha256"] = state_hash
        key = (prompts, targets.tolist(), state_hash)
    else:
        prompts, targets, families = mixed_development(model.tokenizer, seed)
        key = (prompts, targets.tolist())
    digest = hashlib.sha256(repr(key).encode()).hexdigest()
    cache = folder / destination.name / digest
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Reusing {len(parts)} J++ checkpoints. Development prompts: {families}", flush=True)
    counts = torch.tensor(data["jpp"]["counts"])
    matrices, data["jpp"] = mix_saved(
        model, addresses, visits, parts, counts, config.hidden_size, cache,
        data["windows_per_job"], prompts, targets, dev=states)
    data["jpp"].update(development=families, development_sha256=digest)
    weights = {}
    for visit, matrix in zip(visits, matrices, strict=True):
        weights[f"{visit}.weight"] = matrix
        weights[f"{visit}.bias"] = matrix.new_zeros(matrix.shape[0])
    save_variant(destination, data, weights)
    print(destination)
