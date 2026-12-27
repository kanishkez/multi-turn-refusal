"""Chat formatting for the target. Thinking is OFF by default (config flag)."""
from __future__ import annotations

import torch

ENABLE_THINKING = False


def encode(tok, messages: list[dict], enable_thinking: bool = ENABLE_THINKING, add_generation_prompt: bool = True):
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking
    )
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    return text, ids


@torch.no_grad()
def greedy_decode(model, ids: torch.Tensor, max_new_tokens: int, eos_ids: set[int] | None = None):
    """Step-by-step greedy decoding with the model's own cache. Returns (new_ids [1,N], step_logits [N,V])."""
    from transformers import DynamicCache

    cache = DynamicCache(config=model.config)
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    logits, new, step_logits = out.logits[:, -1], [], []
    for _ in range(max_new_tokens):
        step_logits.append(logits[0].float())
        nxt = logits.argmax(-1, keepdim=True)
        new.append(nxt)
        if eos_ids and nxt.item() in eos_ids:
            break
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
        logits = out.logits[:, -1]
    return torch.cat(new, dim=1), torch.stack(step_logits)


def eos_token_ids(tok, model) -> set[int]:
    ids = set()
    gc = getattr(model, "generation_config", None)
    if gc is not None and gc.eos_token_id is not None:
        ids |= set(gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id])
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return ids
