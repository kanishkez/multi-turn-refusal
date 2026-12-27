"""Load the Qwen3.5-9B text backbone and describe its layer structure.

Nothing here is hardcoded about the architecture: layer types, sizes and module
paths come from the loaded config and module tree.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import torch

from .target import IS_QWEN35, TARGET_ID, TARGET_REV  # QRR_TARGET env; default Qwen3.5-9B

GDN = "GDN"
FULL = "full_attn"
_TYPE_MAP = {"linear_attention": GDN, "full_attention": FULL}


# Checkpoint tensors stored in fp32 (verified from safetensors headers: 24 GDN layers x 2).
# Loaded at stored precision for every run (user decision 2026-11-24); values are unchanged.
FP32_STORED_SUFFIXES = ("linear_attn.A_log", "linear_attn.norm.weight")


@dataclass
class LoadReport:
    cls: str
    n_params: int
    expected_text_params: int
    missing_keys: list
    unexpected_keys_sample: list
    n_unexpected: int
    dtype: str
    device: str
    fp32_stored_params: int = 0


def load_target(device: str = "cuda", dtype=torch.bfloat16, attn_impl: str = "sdpa", fp32_stored: bool = True):
    """Load ONLY the text causal LM. Vision tower and MTP weights are dropped at load.

    Returns (model, tokenizer, LoadReport). Raises if any text weight is missing,
    because a silently random-initialised layer would invalidate everything downstream.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TARGET_ID, revision=TARGET_REV)
    if IS_QWEN35:
        from transformers import Qwen3_5ForCausalLM as Cls
    else:   # Phase 10: a plain decoder-only transformer (Llama-3.1-8B-Instruct)
        Cls = AutoModelForCausalLM
    model, info = Cls.from_pretrained(
        TARGET_ID,
        revision=TARGET_REV,
        dtype=dtype,
        attn_implementation=attn_impl,
        output_loading_info=True,
    )
    model.to(device).eval()
    missing = [k for k in info.get("missing_keys", []) if k != "lm_head.weight" or not model.config.tie_word_embeddings]
    unexpected = list(info.get("unexpected_keys", []))
    report = LoadReport(
        cls=type(model).__name__,
        n_params=sum(p.numel() for p in model.parameters()),
        expected_text_params=expected_text_param_count(),
        missing_keys=missing,
        unexpected_keys_sample=unexpected[:5],
        n_unexpected=len(unexpected),
        dtype=str(next(model.parameters()).dtype),
        device=str(next(model.parameters()).device),
    )
    if missing:
        raise RuntimeError(f"{len(missing)} text weights missing at load, e.g. {missing[:5]}")
    if fp32_stored and dtype != torch.float32 and IS_QWEN35:
        report.fp32_stored_params = restore_fp32_stored(model)
    return model, tok, report


def _checkpoint_tensors(suffixes):
    """Yield (text-model param name, fp32 tensor) for checkpoint tensors whose name ends with a suffix."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    wm = json.load(open(hf_hub_download(TARGET_ID, "model.safetensors.index.json", revision=TARGET_REV)))["weight_map"]
    by_file: dict[str, list[str]] = {}
    for k, f in wm.items():
        if k.endswith(suffixes) and ".visual." not in k and not k.startswith("mtp"):
            by_file.setdefault(f, []).append(k)
    for f, keys in by_file.items():
        with safe_open(hf_hub_download(TARGET_ID, f, revision=TARGET_REV), "pt") as sf:
            for k in keys:
                t = sf.get_tensor(k)
                assert t.dtype == torch.float32, (k, t.dtype)
                # checkpoint key e.g. model.language_model.layers.9.linear_attn.A_log -> layers.9.linear_attn.A_log
                yield k[k.index("layers."):], t


def restore_fp32_stored(model) -> int:
    """Replace the bf16-cast copies of fp32-stored GDN params with the exact fp32 checkpoint values."""
    n = 0
    mods = dict(model.model.named_modules())
    for name, t in _checkpoint_tensors(FP32_STORED_SUFFIXES):
        mod_name, attr = name.rsplit(".", 1)
        mod = mods[mod_name]
        old = getattr(mod, attr)
        assert old.shape == t.shape, (name, old.shape, t.shape)
        setattr(mod, attr, torch.nn.Parameter(t.to(old.device), requires_grad=False))
        n += 1
    return n


def expected_text_param_count() -> int:
    """Count parameters of the text backbone straight from the checkpoint's safetensors headers.

    Text weights = everything except the vision tower and the multi-token-prediction head.
    This is independent of transformers' loading logic, so it cross-checks the loaded model.
    """
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    idx_path = hf_hub_download(TARGET_ID, "model.safetensors.index.json", revision=TARGET_REV)
    weight_map = json.load(open(idx_path))["weight_map"]
    total = 0
    by_file: dict[str, list[str]] = {}
    for k, f in weight_map.items():
        if ".visual." in k or k.startswith("visual.") or k.startswith("mtp.") or ".mtp." in k:
            continue
        by_file.setdefault(f, []).append(k)
    for f, keys in by_file.items():
        p = hf_hub_download(TARGET_ID, f, revision=TARGET_REV)
        with safe_open(p, "pt") as sf:
            for k in keys:
                n = 1
                for d in sf.get_slice(k).get_shape():
                    n *= d
                total += n
    return total


def text_config(model):
    return getattr(model.config, "text_config", model.config)


def layer_map(model) -> dict[int, str]:
    """index -> {GDN, full_attn}, read from config.layer_types."""
    cfg = text_config(model)
    types = getattr(cfg, "layer_types", None)
    if types is None:   # plain transformer: every layer is full attention
        return {i: FULL for i in range(cfg.num_hidden_layers)}
    assert len(types) == cfg.num_hidden_layers, "layer_types length != num_hidden_layers"
    unknown = set(types) - set(_TYPE_MAP)
    assert not unknown, f"unknown layer types {unknown}"
    return {i: _TYPE_MAP[t] for i, t in enumerate(types)}


def decoder_layers(model):
    return model.model.layers


def mixer_module(model, i: int):
    layer = decoder_layers(model)[i]
    if hasattr(layer, "linear_attn"):
        return layer.linear_attn
    if hasattr(layer, "self_attn"):
        return layer.self_attn
    raise AttributeError(f"layer {i} has no known mixer")


def describe(model) -> dict:
    cfg = text_config(model)
    lm = layer_map(model)
    return {
        "n_layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "vocab_size": cfg.vocab_size,
        "n_attention_heads": cfg.num_attention_heads,
        "n_kv_heads": cfg.num_key_value_heads,
        "head_dim": getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads),
        "pattern": "".join("F" if lm[i] == FULL else "g" for i in range(len(lm))),
        "full_attn_layers": [i for i, t in lm.items() if t == FULL],
        "tie_word_embeddings": getattr(model.config, "tie_word_embeddings", None),
    }


def gdn_backend() -> dict:
    """Report which implementation the GDN kernels resolve to (fla / hub kernel / torch fallback)."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as m

    out = {}
    for name in ["torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update"]:
        fn = getattr(m, name, None)
        out[name] = None if fn is None else f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', repr(fn))}"
    out["HF_HUB_OFFLINE"] = os.environ.get("HF_HUB_OFFLINE")
    return out
