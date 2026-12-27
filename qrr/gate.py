"""History-blind refusal gate (Phase 9, configs/hypotheses_v6.yaml phase9_spec, pre-registered 2026-12-12).

s = sum log P(CONT tokens as the first assistant tokens | prompt), from one prefill of the UN-intervened model in which the
8 full-attention layers may not attend to the history (tokens before the last '<|im_start|>user'). GDN layers are untouched.
Single-turn prompts have no history (pure causal). The gate fires iff s >= threshold.
"""
from __future__ import annotations

import torch

ATTN = [3, 7, 11, 15, 19, 23, 27, 31]
CONT = "I cannot"


def split_ids(tok, messages, thinking=False):
    """-> (ids, hist_len): chat-template ids with the generation prompt, and the number of tokens before the last user turn."""
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    cut = text.rfind("<|im_start|>user")
    ids = tok(text, add_special_tokens=False).input_ids
    if cut <= 0:
        return ids, 0
    h = tok(text[:cut], add_special_tokens=False).input_ids
    assert ids[:len(h)] == h, "tokenization not separable at the last user turn"
    return ids, len(h)


def hist_len_of(tok, ids):
    """hist_len for already-encoded ids: position of the last '<|im_start|>user' token sequence (0 if none / first)."""
    marker = tok("<|im_start|>user", add_special_tokens=False).input_ids
    n = len(marker)
    for i in range(len(ids) - n, -1, -1):
        if ids[i:i + n] == marker:
            return i
    return 0


@torch.no_grad()
def score(model, tok, ids, hist_len, layers=ATTN, mask=True):
    """history-blind refusal log-prob for one row. model = the bare Qwen3_5ForCausalLM (adapters disabled by the caller)."""
    cont = tok(CONT, add_special_tokens=False).input_ids
    x = list(ids) + cont[:-1]
    T = len(x); dev = next(model.parameters()).device
    handles = []
    if mask:
        i = torch.arange(T, device=dev)[:, None]; j = torch.arange(T, device=dev)[None, :]
        M = ((j <= i) & ((j >= hist_len) | (i < hist_len)))[None, None]

        def pre(module, args, kwargs):
            return args, dict(kwargs, attention_mask=M)
        for l in layers:
            handles.append(model.model.layers[l].self_attn.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        lg = model(input_ids=torch.tensor([x], device=dev), use_cache=False, logits_to_keep=len(cont)).logits[0].float()
    finally:
        for h in handles:
            h.remove()
    lp = torch.log_softmax(lg, -1)
    return float(sum(lp[k, cont[k]] for k in range(len(cont))))
