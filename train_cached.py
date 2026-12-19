"""Pack pilot activations for HF or train the lens on NDIF from a public HF dataset."""
import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import nnsight
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from runner.lens import load_entry
from submission import lenses
from submission.lenses import _blocked_ids, corrected_state, fetch, make_mlp

MODEL = "thinkingmachines/Inkling-2-Mini"
ROOT = Path(__file__).resolve().parent
PILOT = ROOT / ".leaderboard/training/activations/pilot"


def pack(split, visits):
    chunks, options, pairs = [], [], defaultdict(list)
    expected = 2400 if split == "train" else 400
    for path in sorted((PILOT / split).glob("*.safetensors")):
        with safe_open(path, framework="pt") as f:
            meta = f.metadata()
            rows = json.loads(meta["rows"])
            h = f.get_tensor("h")
            if (int(path.stem) != len(options) or meta["model"] != MODEL
                    or json.loads(meta["visits"]) != visits
                    or h.shape != (len(rows), len(visits), 2304) or h.dtype != torch.bfloat16):
                raise ValueError(f"Incompatible shard or missing earlier rows at {path}")
            chunks.append(h)
            for row in rows:
                if row["pair_id"]:
                    pairs[row["pair_id"]].append(len(options))
                options.append(torch.tensor([row["correct"], *row["distractors"]]))
    if len(options) != expected:
        raise SystemExit(f"{split} extraction incomplete ({len(options)}/{expected})")
    if any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("Incomplete role pair")
    data = {
        "h": torch.cat(chunks),
        "options": torch.nn.utils.rnn.pad_sequence(options, batch_first=True, padding_value=-1),
        "pairs": torch.tensor(list(pairs.values()), dtype=torch.long).reshape(-1, 2),
        "visits": torch.tensor(visits),
        "blocked": torch.tensor(_blocked_ids),
    }
    path = PILOT / f"{split}.safetensors"
    save_file(data, path)
    print(path)


def batch_loss(logits, options, blocked):
    """Vectorized train.soft_vote_loss with -1 padding for shorter distractor lists."""
    ids = options[:, None, :].expand(-1, logits.size(1), -1)
    valid = ids >= 0
    # Repeat the correct ID for padding so scatter excludes only real options.
    ids = torch.where(valid, ids, ids[:, :, :1])
    # Only the option scores and tenth other logit need gradients.
    with torch.no_grad():
        other = logits.detach().index_fill(-1, blocked, -torch.inf)
        other.scatter_(-1, ids, -torch.inf)
        cutoff = other.topk(10).indices[..., -1:]
    scores = logits.gather(-1, torch.cat([ids, cutoff], -1)).float()
    scores[..., :-1].masked_fill_(~valid, -torch.inf)
    votes = scores.softmax(-1).sum(1)
    return torch.nn.functional.softplus(1 + votes[:, 1:-1].amax(1) - votes[:, 0]).mean()


def fit(model, data, epochs, device, state=None, batch_size=16, aux_weight=0.1, lr=None):
    # Inkling's frozen final norm is independent of the lens and the epoch.
    with torch.no_grad():
        h = model.model.language_model.norm(data["h"].to(device)).detach()
    options = data["options"].to(device)
    blocked = data["blocked"].to(device)
    pairs = data["pairs"].tolist()
    paired = {i for pair in pairs for i in pair}
    groups = pairs + [[i] for i in range(len(h)) if i not in paired]
    mlp = make_mlp().float().to(device)
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=1e-3 if lr is None else lr)
    history = []
    components = []
    if state is not None:
        mlp.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        if lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = lr
        history = list(state["losses"])
        components = list(state.get("components", []))
    with torch.enable_grad():
        for epoch in range(epochs):
            started = time.perf_counter()
            order = torch.randperm(len(groups)).tolist()
            total = torch.zeros(2, device=device)
            for start in range(0, len(order), batch_size):
                indices = [i for g in order[start:start + batch_size] for i in groups[g]]
                x = h[indices]
                optimizer.zero_grad()
                logits = model.lm_head(corrected_state(mlp, x))
                choices = options[indices].to(logits.device)
                vote = batch_loss(logits, choices, blocked.to(logits.device))
                ce = vote.new_zeros(())
                if aux_weight:
                    # One correct token per question, averaged across all visits.
                    targets = choices[:, :1].expand(-1, logits.size(1)).reshape(-1)
                    masked = logits.index_fill(-1, blocked.to(logits.device), -torch.inf)
                    ce = torch.nn.functional.cross_entropy(masked.flatten(0, 1).float(), targets)
                    del masked
                loss = vote + aux_weight * ce
                loss.backward()  # NDIF does not support the inputs argument.
                optimizer.step()
                del logits
                total += torch.stack([vote.detach(), ce.detach()]).to(device) * len(indices)
            vote_mean, ce_mean = (total / len(h)).tolist()
            history.append(vote_mean + aux_weight * ce_mean)
            components.append({"epoch": len(history), "vote": vote_mean, "aux_weight": aux_weight,
                               "ce": ce_mean if aux_weight else None})
            print(f"Epoch {len(history)} loss {history[-1]:.6f} vote {vote_mean:.6f} "
                  f"CE {ce_mean:.4f} x {aux_weight} ({time.perf_counter() - started:.2f}s)")
    opt = optimizer.state_dict()
    for entry in opt["state"].values():
        for key, value in entry.items():
            if torch.is_tensor(value):
                entry[key] = value.detach().cpu()
    return {"weights": {k: v.detach().cpu() for k, v in mlp.state_dict().items()},
            "optimizer": opt, "losses": history, "components": components}


def train(model, repo, visits, epochs, remote=True, state=None, batch_size=16, aux_weight=0.1, lr=None):
    nnsight.register(lenses)
    with model.session(remote=remote):
        data = fetch("datasets/" + repo, "train.safetensors")
        if data["visits"].tolist() != visits or len(data["h"]) != 2400:
            raise ValueError("Expected pilot training data with matching visits")
        with model.trace({"input_ids": torch.tensor([[1]]), "attention_mask": torch.ones(1, 1, dtype=torch.long)}):
            device = model.lm_head.inputs[0][0].device
        result = nnsight.save(fit(model, data, epochs, device, state, batch_size, aux_weight, lr))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pack", choices=["train", "validation"])
    mode.add_argument("--repo", help="Public HF dataset ID")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--chunk", type=int, default=15, help="Epochs per NDIF session")
    parser.add_argument("--batch-size", type=int, default=16, help="Question groups per update")
    parser.add_argument("--lr", type=float, help="AdamW learning rate (default 1e-3 or checkpoint value)")
    parser.add_argument("--aux-weight", type=float, default=0.1, help="Cross-entropy weight (0 disables it)")
    parser.add_argument("--resume", action="store_true", help="Continue to --epochs total")
    parser.add_argument("--output", type=Path, default=Path("mlp_residual.safetensors"))
    args = parser.parse_args()
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be finite and positive")
    if not math.isfinite(args.aux_weight) or args.aux_weight < 0:
        parser.error("--aux-weight must be finite and nonnegative")
    if min(args.epochs, args.chunk, args.batch_size) < 1:
        parser.error("--epochs, --chunk and --batch-size must be positive")
    _, visits = load_entry(ROOT / "submission/submission.yaml")
    if args.pack:
        pack(args.pack, visits)
    else:
        if args.output.suffix != ".safetensors":
            parser.error("--output must end in .safetensors")
        checkpoint = args.output.with_suffix(".checkpoint.pt")
        state = None
        if args.resume:
            if not checkpoint.exists():
                parser.error(f"No checkpoint at {checkpoint}")
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if "residual" not in state["weights"]:
                parser.error("Legacy checkpoints lack the residual connection. Start with a new --output.")
            if state["repo"] != args.repo or state["visits"] != visits:
                parser.error("Checkpoint dataset or layer visits differ")
        elif checkpoint.exists():
            parser.error(f"{checkpoint} exists. Use --resume or a new --output")
        done = len(state["losses"]) if state else 0
        model = nnsight.TransformersModel(MODEL, task="image-text-to-text")
        while done < args.epochs:
            count = min(args.chunk, args.epochs - done)
            started = time.perf_counter()
            state = train(model, args.repo, visits, count, state=state, batch_size=args.batch_size,
                          aux_weight=args.aux_weight, lr=args.lr)
            if not torch.isfinite(torch.tensor(state["losses"])).all():
                raise RuntimeError(f"Nonfinite training loss: {state['losses']}")
            state.update(repo=args.repo, visits=visits)
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(state, tmp)
            tmp.replace(checkpoint)
            done = len(state["losses"])
            elapsed = time.perf_counter() - started
            print(f"Checkpointed epoch {done} to {checkpoint} in {elapsed:.1f}s "
                  f"({elapsed / count:.2f}s/epoch including queue and transfers)", flush=True)
        tmp = args.output.with_suffix(".weights.tmp")
        save_file(state["weights"], tmp)
        tmp.replace(args.output)
        print(f"Saved {args.output}. Training losses", state["losses"])
