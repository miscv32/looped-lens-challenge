"""Average current-and-future or exact final-position Jacobians."""


def position_bounds(length, same_position):
    # A singleton slice on both sides isolates the final diagonal block.
    return (length - 1, length) if same_position else (16, length - 1)


def fit_jlens(model, tokens, addresses, batch, same_position=False):
    import nnsight
    import torch

    first, end = position_bounds(tokens.shape[1], same_position)
    with model.session(remote=True):
        sums = []
        for step, row in enumerate(tokens):
            ids = row.long().repeat(batch, 1)
            with torch.enable_grad():
                with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                                 logits_to_keep=1, use_cache=False) as tracer:
                    sources = []
                    for layer, run in addresses:
                        for _ in tracer.iter[run]:
                            block = model.model.language_model.layers[layer]
                            h = block.input
                            # A distinct perturbation even when loop passes reuse an input.
                            delta = torch.zeros_like(h, requires_grad=True)
                            block.input = h + delta
                            sources.append(delta)
                    target = model.model.language_model.norm.input

                    # NDIF releases the graph for input edits when this trace exits.
                    width = target.shape[-1]
                    if step == 0:
                        for x in sources:
                            sums.append(torch.zeros(width, width, device=x.device, dtype=torch.float32))
                    # One output coordinate per replica. Sum over target positions
                    # before differentiating, then average over source positions.
                    total = target[:, first:end].float().sum(1)
                    for start in range(0, width, batch):
                        stop = min(start + batch, width)
                        scalar = total[:, start:stop].diagonal().sum()
                        scalar.backward(retain_graph=stop < width)
                        for acc, source in zip(sums, sources):
                            acc[start:stop].add_(source.grad[:stop-start, first:end].float().mean(1))
                            source.grad = None  # Each batch measures different output rows.
            print(f"J-lens window {step + 1}/{len(tokens)}")
        result = nnsight.save([(acc / len(tokens)).cpu() for acc in sums])
    return result
