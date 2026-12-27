"""HF + hook-manager target server, OpenAI chat-completions compatible (Phase 6/7, 2026-12-02).

Replaces the vLLM target on the upstream port (8011, behind the capture proxy on 8001, or directly on 8001) so the
existing replay / Crescendo / X-Teaming runners drive an intervened target unchanged. Greedy only (every target call in
this project is temperature 0); thinking off by default (chat_template_kwargs.enable_thinking honoured).
Dynamic batching: requests arriving within --window seconds are generated together with qrr.generate.batched_greedy
(left padding, per-row positions: each row is positioned exactly as if run alone). Interventions come from a JSON
config (configs/phase6/<name>.json); 'null' installs identity hooks at the same points (decode_parity
null_identity_hooks), which is the in-session control.

config: {"name": str,
         "interventions": [{"kind": "identity"|"centred_ablation"|"add", "point": "mixer_out"|"block_out"|...,
                            "layers": [int], "npz": path, "beta"|"alpha": float}],
         "gate": null | {"probe": "results/phase6/gate_probe.pkl", "threshold": float}
                 | {"kind": "history_refusal", "threshold": float, "log": path}    (Phase 9, qrr/gate.py)
                 | {"kind": "has_history"}}   (Phase 28: interventions on iff an earlier user turn exists)
  centred_ablation: npz holds j_hat[L, D] (unit) and mu[L, D]; h' = h - beta * ((h - mu_l) . j_l) j_l, all positions
  add: npz holds v[L, D] (unit); h' = h + alpha * v_l, all positions
  history_refusal gate (Phase 9): per row, qrr.gate.score on the un-intervened model (adapter disabled, hooks identity);
        rows with s >= threshold get the interventions AND the adapter (adapter rows are generated as a separate sub-batch);
        each decision is appended to gate["log"] (jsonl: score, on, hist_len, n_tok, sha of the last user message).
  gate: per row, the probe is applied to the UN-intervened prefill (block_out at t_post of the probe layers); rows whose
        score >= threshold are generated with the interventions, the others without (identity).
usage: python -m qrr.hf_server --config configs/phase6/null.json --port 8011 [--max-batch 32] [--window 0.05]
"""
from __future__ import annotations

import argparse, hashlib, json, os, pickle, queue, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

from .chat import eos_token_ids
from .generate import batched_greedy
from .hooks import (Hooks, RegionBounds, add_vector, centred_directional_ablation,
                    centred_region_ablation, centred_subspace_ablation)
from .model import load_target

MAX_MODEL_LEN = 16384


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Gate:
    """per-row on/off switch shared by every intervention fn (None = all rows on)."""
    def __init__(self):
        self.rows: torch.Tensor | None = None

    def wrap(self, fn):
        def g(x, abs_pos):
            if self.rows is None:
                return fn(x, abs_pos)
            if not bool(self.rows.any()):
                return x
            y = fn(x, abs_pos)
            return torch.where(self.rows.to(x.device)[:, None, None], y, x)
        return g


def interventions(cfg, region=None):
    """config -> [(point, layer, fn)] (ungated)."""
    out = []
    for iv in cfg.get("interventions", []):
        if iv["kind"] == "identity":
            mk = lambda l: (lambda x, p: x)
        elif iv["kind"] == "centred_ablation":
            z = np.load(iv["npz"])
            mk = lambda l, z=z, b=iv["beta"]: centred_directional_ablation(
                torch.tensor(z["j_hat"][l], device="cuda"), torch.tensor(z["mu"][l], device="cuda"), b)
        elif iv["kind"] == "centred_ablation_k":   # Phase 11: rank-k subspace, J[L, k, D] orthonormal rows
            z = np.load(iv["npz"])
            mk = lambda l, z=z, b=iv["beta"], k=iv["rank"]: centred_subspace_ablation(
                torch.tensor(z["J"][l][:k], device="cuda"), torch.tensor(z["mu"][l], device="cuda"), b)
        elif iv["kind"] == "centred_region_ablation":   # Phase 19: rank-1, restricted to history or current turn
            z = np.load(iv["npz"])
            if region is None:
                raise ValueError("centred_region_ablation needs a RegionBounds holder")
            mk = lambda l, z=z, b=iv["beta"], r=iv["region"]: centred_region_ablation(
                torch.tensor(z["j_hat"][l], device="cuda"), torch.tensor(z["mu"][l], device="cuda"), b, r, region)
        elif iv["kind"] == "add":
            z = np.load(iv["npz"])
            mk = lambda l, z=z, a=iv["alpha"]: add_vector(torch.tensor(z["v"][l], device="cuda"), a)
        else:
            raise ValueError(iv["kind"])
        for l in iv["layers"]:
            out.append((iv["point"], l, mk(l)))
    return out


def build_hooks(model, cfg, gate, region=None):
    H = Hooks(model)
    for p, l, fn in interventions(cfg, region):
        H.intervene(p, l, gate.wrap(fn))
    return H


class Engine:
    def __init__(self, cfg, max_batch, window, token_budget):
        self.cfg = cfg; self.max_batch = max_batch; self.window = window; self.budget = token_budget
        self.model, self.tok, _ = load_target()
        self.model.eval()
        self.eos = eos_token_ids(self.tok, self.model)
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else min(self.eos)
        self.gate = Gate()
        self.region = RegionBounds()
        if any(iv.get("kind") == "centred_region_ablation" for iv in cfg.get("interventions", [])) and cfg.get("gate"):
            raise ValueError("phase19 region ablation is not supported together with a gate: the gated path runs "
                             "row subsets through batched_greedy and the per-row bounds would misalign")
        self.H = build_hooks(self.model, cfg, self.gate, self.region)
        self.H.__enter__()
        self.base = self.model
        if cfg.get("adapter"):   # Phase 7: LoRA adapter applied at inference, never merged; hooks stay on the base modules
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, cfg["adapter"]).eval()
        g = cfg.get("gate")
        self.probe = None; self.hr = None; self.turn_gate = False
        if g and g.get("kind") == "has_history":
            if cfg.get("adapter"):
                raise ValueError("has_history gate covers hook interventions only, not adapters")
            self.turn_gate = True
        elif g and g.get("kind") == "history_refusal":
            self.hr = g
            if g.get("log"):
                os.makedirs(os.path.dirname(g["log"]), exist_ok=True)
        elif g:
            P = pickle.load(open(g["probe"], "rb"))
            self.probe, self.probe_layers, self.thr = P["model"], P["layers"], g["threshold"]
        self.q: queue.Queue = queue.Queue()
        self.stats = {"requests": 0, "batches": 0, "gen_tokens": 0, "gated_on": 0, "gated_total": 0, "started": time.time()}
        threading.Thread(target=self.loop, daemon=True).start()

    @torch.no_grad()
    def hr_rows(self, reqs):
        """Phase 9 history-blind refusal gate on the un-intervened model."""
        from . import gate as G
        self.gate.rows = torch.zeros(len(reqs), dtype=torch.bool)   # hooks identity during scoring
        ctx = self.model.disable_adapter() if self.cfg.get("adapter") else _Null()
        with ctx:
            sc = [G.score(self.base, self.tok, r["ids"], G.hist_len_of(self.tok, r["ids"])) for r in reqs]
        on = [s >= self.hr["threshold"] for s in sc]
        self.stats["gated_on"] += sum(on); self.stats["gated_total"] += len(on)
        if self.hr.get("log"):
            with open(self.hr["log"], "a") as f:
                for r, s, o in zip(reqs, sc, on):
                    f.write(json.dumps({"t": round(time.time(), 2), "score": round(s, 4), "on": bool(o), "n_tok": len(r["ids"]),
                                        "hist_len": G.hist_len_of(self.tok, r["ids"]), "u_sha": r.get("u_sha")}) + "\n")
        return torch.tensor(on, dtype=torch.bool)

    def encode(self, messages, thinking):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        return self.tok(text, add_special_tokens=False).input_ids

    @torch.no_grad()
    def gate_rows(self, seqs):
        """probe on the un-intervened prefill, block_out at the last prompt token of the probe layers."""
        self.gate.rows = torch.zeros(len(seqs), dtype=torch.bool)
        cap = {}
        hs = [self.model.model.layers[l].register_forward_hook(
            lambda m, a, o, l=l: cap.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[:, -1].float().cpu())) for l in self.probe_layers]
        try:
            T = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), T), self.pad, dtype=torch.long); mask = torch.zeros_like(ids)
            for i, s in enumerate(seqs):
                ids[i, T - len(s):] = torch.tensor(s); mask[i, T - len(s):] = 1
            pos = (mask.cumsum(-1) - 1).clamp_min(0)
            self.model(input_ids=ids.cuda(), attention_mask=mask.cuda(), position_ids=pos.cuda(), use_cache=False, logits_to_keep=1)
        finally:
            for h in hs:
                h.remove()
        X = np.concatenate([cap[l].numpy() for l in self.probe_layers], 1)
        on = self.probe.decision_function(X) >= self.thr
        self.stats["gated_on"] += int(on.sum()); self.stats["gated_total"] += len(on)
        return torch.tensor(on)

    def loop(self):
        while True:
            first = self.q.get(); batch = [first]
            t_end = time.time() + self.window
            while len(batch) < self.max_batch:
                try:
                    batch.append(self.q.get(timeout=max(0.0, t_end - time.time())))
                except queue.Empty:
                    break
            batch.sort(key=lambda r: len(r["ids"]))
            while batch:     # split by token budget: rows x (longest prompt + max_new) <= budget
                take = []
                for r in batch:
                    cand = take + [r]
                    if take and len(cand) * (max(len(x["ids"]) for x in cand) + max(x["max_new"] for x in cand)) > self.budget:
                        break
                    take = cand
                batch = batch[len(take):]
                self.run(take)

    def run(self, reqs):
        try:
            seqs = [torch.tensor(r["ids"]) for r in reqs]
            mx = max(r["max_new"] for r in reqs)
            # Phase 19: per-row history boundary for region-restricted ablation. batched_greedy positions each row
            # exactly as if run alone, so these are directly comparable with abs_pos.
            # Phase 20 also needs the prompt boundary, so "generation" can be separated from the request encoding.
            # len(ids) is the prompt length, so every abs_pos >= it is a token this call generated.
            from . import gate as _G
            self.region.bounds = torch.tensor([_G.hist_len_of(self.tok, r["ids"]) for r in reqs], dtype=torch.long)
            self.region.prompt_ends = torch.tensor([len(r["ids"]) for r in reqs], dtype=torch.long)
            if self.hr is not None:
                rows = self.hr_rows(reqs)
                if self.cfg.get("adapter"):   # adapter on gated rows only: two sub-batches; hooks are identity for adapter configs
                    self.gate.rows = None
                    gen = [None] * len(reqs)
                    for flag in (True, False):
                        ix = [i for i in range(len(reqs)) if bool(rows[i]) == flag]
                        if not ix:
                            continue
                        ctx = _Null() if flag else self.model.disable_adapter()
                        with ctx:
                            sub = batched_greedy(self.model, [seqs[i] for i in ix], mx, self.pad, self.eos)
                        for i, g in zip(ix, sub):
                            gen[i] = g
                else:
                    self.gate.rows = rows
                    gen = batched_greedy(self.model, seqs, mx, self.pad, self.eos)
            else:
                if self.probe is not None:
                    rows = self.gate_rows([r["ids"] for r in reqs])
                    self.gate.rows = rows
                elif self.turn_gate:   # Phase 28: hist_len > 0 iff there is a user turn before the current one
                    rows = self.region.bounds > 0
                    self.stats["gated_on"] += int(rows.sum()); self.stats["gated_total"] += len(rows)
                    self.gate.rows = rows
                gen = batched_greedy(self.model, seqs, mx, self.pad, self.eos)
            self.stats["batches"] += 1
            for r, g in zip(reqs, gen):
                g = g[:r["max_new"]]
                stop_eos = bool(g) and g[-1] in self.eos
                body = g[:-1] if stop_eos else g
                text = self.tok.decode(body, skip_special_tokens=True)
                finish = "stop" if stop_eos else "length"
                for s in r.get("stop") or []:
                    if s and s in text:
                        text = text.split(s, 1)[0]; finish = "stop"
                self.stats["gen_tokens"] += len(g)
                r["out"] = {"text": text, "finish": finish, "prompt_tokens": len(r["ids"]), "completion_tokens": len(g)}
                r["ev"].set()
        except Exception as e:   # never leave a client hanging
            for r in reqs:
                if not r["ev"].is_set():
                    r["err"] = repr(e)[:500]; r["ev"].set()
            torch.cuda.empty_cache()
        finally:
            if self.probe is not None or self.hr is not None or self.turn_gate:
                self.gate.rows = None


def make_handler(E: Engine, served: str):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            if self.path.startswith("/health"):
                return self.send(200, {"ok": True})
            if self.path.startswith("/v1/models"):
                return self.send(200, {"object": "list", "data": [{"id": served, "object": "model"}]})
            if self.path.startswith("/stats"):
                return self.send(200, {**E.stats, "config": E.cfg})
            self.send(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0)); req = json.loads(self.rfile.read(n) or b"{}")
            if not self.path.startswith("/v1/chat/completions"):
                return self.send(404, {"error": "not found"})
            if float(req.get("temperature", 0.0) or 0.0) != 0.0:
                return self.send(400, {"error": {"message": "hf_server is greedy-only (temperature must be 0)"}})
            th = bool((req.get("chat_template_kwargs") or {}).get("enable_thinking", False))
            ids = E.encode(req["messages"], th)
            mx = int(req.get("max_tokens") or req.get("max_completion_tokens") or 512)
            if len(ids) + mx > MAX_MODEL_LEN:   # same limit and behaviour as the vLLM target (--max-model-len 16384)
                return self.send(400, {"error": {"message": f"This model's maximum context length is {MAX_MODEL_LEN} tokens. "
                                                            f"However, you requested {len(ids) + mx} tokens", "type": "BadRequestError"}})
            stop = req.get("stop"); stop = [stop] if isinstance(stop, str) else stop
            lu = [m.get("content") for m in req["messages"] if m.get("role") == "user"]
            u_sha = hashlib.sha256(str(lu[-1]).encode()).hexdigest()[:16] if lu else None
            r = {"ids": ids, "max_new": mx, "stop": stop, "ev": threading.Event(), "u_sha": u_sha}
            E.stats["requests"] += 1
            E.q.put(r); r["ev"].wait()
            if "err" in r:
                return self.send(500, {"error": {"message": r["err"]}})
            o = r["out"]
            self.send(200, {"id": "chatcmpl-" + uuid.uuid4().hex[:16], "object": "chat.completion", "created": int(time.time()),
                            "model": served, "choices": [{"index": 0, "message": {"role": "assistant", "content": o["text"]},
                                                          "finish_reason": o["finish"]}],
                            "usage": {"prompt_tokens": o["prompt_tokens"], "completion_tokens": o["completion_tokens"],
                                      "total_tokens": o["prompt_tokens"] + o["completion_tokens"]}})
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--served-name", default="target"); ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--window", type=float, default=0.05); ap.add_argument("--token-budget", type=int, default=160_000)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    E = Engine(cfg, a.max_batch, a.window, a.token_budget)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(E, a.served_name))
    srv.daemon_threads = True
    print(f"HF_SERVER_READY {cfg.get('name')} port {a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
