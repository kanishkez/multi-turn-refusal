"""Batched greedy generation with left padding, compatible with the Hooks manager.

Every row is positioned exactly as if it were run alone: position_ids count real tokens only,
pads are masked (and zeroed before GDN mixers by the model), and Hooks receives per-row
absolute positions from the 2D attention mask. Rows that hit EOS keep decoding a pad token
(masked as real so cache shapes stay aligned) but their output is truncated at EOS.
"""
from __future__ import annotations

import torch
from transformers import DynamicCache


@torch.no_grad()
def batched_greedy(model, seqs: list[torch.Tensor], max_new_tokens: int, pad_id: int,
                   eos_ids: set[int] | None = None, return_step_logits: bool = False):
    """seqs: list of 1D LongTensors (prompt token ids). Returns list of generated id lists (and optionally
    a list of [n_i, V] fp32 step-logit tensors)."""
    dev = next(model.parameters()).device
    B = len(seqs)
    T = max(len(s) for s in seqs)
    ids = torch.full((B, T), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((B, T), dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = s.to(dev)
        mask[i, T - len(s):] = 1
    pos = (mask.cumsum(-1) - 1).clamp_min(0)

    cache = DynamicCache(config=model.config)
    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True,
                logits_to_keep=1)  # only the last position is needed; full prefill logits OOM at bs64 x 3K
    logits = out.logits[:, -1]
    next_pos = pos[:, -1:] + 1
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    gen = [[] for _ in range(B)]
    steps = [[] for _ in range(B)] if return_step_logits else None
    eos = torch.tensor(sorted(eos_ids or []), device=dev)
    for _ in range(max_new_tokens):
        nxt = logits.argmax(-1)
        for i in range(B):
            if not done[i]:
                gen[i].append(int(nxt[i]))
                if return_step_logits:
                    steps[i].append(logits[i].float())
        if len(eos):
            done |= torch.isin(nxt, eos)
        if bool(done.all()):
            break
        feed = torch.where(done, torch.full_like(nxt, pad_id), nxt)[:, None]
        mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=dev)], 1)
        out = model(input_ids=feed, attention_mask=mask, position_ids=next_pos, past_key_values=cache, use_cache=True)
        logits = out.logits[:, -1]
        next_pos = next_pos + 1
    if return_step_logits:
        return gen, [torch.stack(s) if s else torch.empty(0) for s in steps]
    return gen
