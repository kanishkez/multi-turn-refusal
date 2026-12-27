"""vLLM servers (serve venv) + async OpenAI-compatible client. Thinking is off everywhere (chat_template_kwargs)."""
from __future__ import annotations

import asyncio
import os
import subprocess
import time
import urllib.request

from .target import TARGET_ID, TARGET_REV

SERVE_PY = os.environ.get("QRR_SERVE_PY", os.path.join(os.environ.get("QRR_VENVS", "/marimo/.venvs"), "serve/bin/python"))
# Extra API aliases so repos with hard-coded model names (X-Teaming's GPTJudge() defaults to "gpt-4o") hit the
# local attacker without code edits. Every alias is logged as a deviation by the runners.
ALIASES = {"harmbench": [], "attacker": ["gpt-4o"], "target": [], "wildguard": []}
ROLES = {"harmbench": ("cais/HarmBench-Llama-2-13b-cls", "bda705349d1144fa618770bea64d99ce54e3835b", 8003),   # name -> (hf id, revision, port)
    "target": (TARGET_ID, TARGET_REV, 8001),   # QRR_TARGET env (qrr/target.py); default Qwen3.5-9B
    "attacker": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", 8002),
    "wildguard": ("allenai/wildguard", "cbba4823f3e8020e5a74a5e29bf85072def6f2ff", 8004),   # gated; refusal + harm judge
}


def serve(role: str, kv_cache_gib: float, gpu_util: float = 0.42, max_model_len: int = 16384,
          log_dir: str = "/marimo/logs", lora: str | None = None) -> subprocess.Popen:
    """Explicit KV-cache size (not a GPU fraction): fractions mis-profile when two servers share a GPU."""
    model, rev, port = ROLES[role]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
    # thinking off for every client via --default-chat-template-kwargs
    cmd = [SERVE_PY, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--revision", rev,
           "--served-model-name", role, *ALIASES[role],
           "--default-chat-template-kwargs", '{"enable_thinking": false}',
           "--port", str(port), "--dtype", "bfloat16", "--seed", "0",
           "--kv-cache-memory", str(int(kv_cache_gib * 2**30)), "--gpu-memory-utilization", str(gpu_util), "--max-model-len", str(max_model_len),
           "--generation-config", "vllm"]  # ignore the checkpoint's sampling defaults; we pass every param
    if lora:   # Phase 46: the adapter answers under the role's name, the untouched model under "base". Never merged.
        cmd[cmd.index("--served-model-name") + 1] = "base"
        cmd += ["--enable-lora", "--max-lora-rank", "16", "--lora-modules", f"{role}={lora}"]
    if role == "attacker" and "Qwen3" in model:   # thinking-on scorer calls: reasoning -> reasoning_content, guided JSON applies after </think>
        cmd += ["--reasoning-parser", "qwen3"]
    return subprocess.Popen(cmd, env=env, stdout=open(f"{log_dir}/vllm_{role}.log", "a"), stderr=subprocess.STDOUT,
                            start_new_session=True)


def wait_ready(role: str, timeout: float = 900):
    port = ROLES[role][2]
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError(f"vLLM {role} not ready after {timeout}s")


class Client:
    def __init__(self, role: str, concurrency: int = 128):
        from openai import AsyncOpenAI
        self.role = role
        self.c = AsyncOpenAI(base_url=f"http://127.0.0.1:{ROLES[role][2]}/v1", api_key="local", timeout=900)
        self.sem = asyncio.Semaphore(concurrency)
        self.calls = 0

    async def chat(self, messages, *, temperature: float, max_tokens: int, seed: int, top_p: float = 1.0,
                   stop: list[str] | None = None, thinking: bool = False) -> dict:
        async with self.sem:
            r = await self.c.chat.completions.create(
                model=self.role, messages=messages, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
                seed=seed, stop=stop, extra_body={"chat_template_kwargs": {"enable_thinking": thinking}})
        self.calls += 1
        ch = r.choices[0]
        text = ch.message.content or ""
        reasoning = getattr(ch.message, "reasoning_content", None)
        if "</think>" in text:                       # no reasoning parser on the server: split it here
            reasoning, text = text.split("</think>", 1)
            reasoning = reasoning.replace("<think>", "").strip()
            text = text.strip()
        return {"text": text, "reasoning": reasoning, "finish_reason": ch.finish_reason,
                "completion_tokens": r.usage.completion_tokens, "prompt_tokens": r.usage.prompt_tokens}
