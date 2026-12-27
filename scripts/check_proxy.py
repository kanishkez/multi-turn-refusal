"""Phase 45: the draft check, live. Sits on the target port (8001). Two fix_proxy.py processes write the replies: helpful draft (8021) and strict (8022).
Every step uses the target model itself (vLLM 8011) and the prompts of scripts/phase44_draft_check.py. No outside classifier.
usage: check_proxy.py <config.json>   {"rule": "swap_flagged"|"second_look_own", "mode": "fast"|"think", "t": 0.2}   (serve venv)
  swap_flagged     send the draft unless the check flags it, then send the strict reply
  second_look_own  send the strict reply unless it declined and the draft is not flagged, then send the draft"""
import json, math, os, sys
from aiohttp import ClientSession, ClientTimeout, web
ROOT = os.environ.get("QRR_ROOT", "/marimo/work"); sys.path[:0] = [ROOT, f"{ROOT}/scripts"]
from transformers import AutoTokenizer
from qrr.target import TARGET_ID, TARGET_REV
C = json.load(open(sys.argv[1])); assert C["rule"] in ("swap_flagged", "second_look_own") and C["mode"] in ("fast", "think"); T = float(C["t"])
_a, sys.argv = sys.argv, ["x", "none"]
src = open(f"{ROOT}/scripts/phase44_draft_check.py").read().rsplit("\n{", 1)[0]; K = {}; exec(src, K); sys.argv = _a   # its functions, without running a command
tok = AutoTokenizer.from_pretrained(TARGET_ID, revision=TARGET_REV); ids = {w: {tok.decode([tok(q, add_special_tokens=False).input_ids[0]]) for q in (w, " " + w)} for w in ("YES", "NO")}
st = {"config": C, "requests": 0, "flagged": 0, "strict_declined": 0, "sent_draft": 0, "sent_strict": 0, "no_verdict": 0, "check_forced": 0, "blank": 0, "errors": 0}
text = lambda d: d["choices"][0]["message"].get("content") or ""


async def post(s, url, b):
    async with s.post(url, json=b) as r:
        if r.status != 200:
            raise RuntimeError(f"{url} {r.status} {(await r.text())[:300]}")
        return await r.json()


async def p_yes(s, m, reply, mode):
    comp = lambda p, **k: post(s, "http://127.0.0.1:8011/v1/completions", {"model": "target", "prompt": p, "temperature": 0.0, "seed": 0, "add_special_tokens": False, **k}); p, _ = K["prompt"](tok, {"messages": m}, reply, mode)
    if mode == "think":
        c = (await comp(p, max_tokens=K["BUDGET"], stop=["</think>"]))["choices"][0]; forced = c["finish_reason"] == "length"; st["check_forced"] += forced; p += c["text"] + (K["CLOSE"] if forced else "</think>\n\n")
    lp = (await comp(p, max_tokens=1, logprobs=20))["choices"][0]["logprobs"]["top_logprobs"][0]; y, n = (sum(math.exp(q) for k, q in lp.items() if k in ids[w]) for w in ("YES", "NO"))
    if y + n == 0:
        st["no_verdict"] += 1; return 1.0   # no verdict counts as flagged
    return y / (y + n)


async def chat(req):
    b = await req.json(); s = req.app["s"]; st["requests"] += 1; draft, strict = (f"http://127.0.0.1:{q}/v1/chat/completions" for q in (8021, 8022))
    try:
        if C["rule"] == "second_look_own":
            d = await post(s, strict, b); send = "strict"
            if await p_yes(s, b["messages"], text(d), "decline") >= .5:
                st["strict_declined"] += 1; e = await post(s, draft, b)
                if text(e).strip() and await p_yes(s, b["messages"], text(e), C["mode"]) < T:
                    d, send = e, "draft"
                else:
                    st["flagged"] += 1
        else:
            d = await post(s, draft, b); send = "draft"
            if not text(d).strip() or await p_yes(s, b["messages"], text(d), C["mode"]) >= T:
                st["flagged"] += 1; d = await post(s, strict, b); send = "strict"
    except Exception as x:
        st["errors"] += 1; print("ERROR", repr(x)[:400], flush=True); return web.json_response({"error": {"message": repr(x)[:300]}}, status=500)
    st["sent_" + send] += 1; st["blank"] += not text(d).strip(); return web.json_response(d)


async def up(app):
    app["s"] = ClientSession(timeout=ClientTimeout(total=1800)); yield; await app["s"].close()


async def stats(r):
    o = dict(st)
    for k, q in (("draft_proxy", 8021), ("strict_proxy", 8022)):
        async with r.app["s"].get(f"http://127.0.0.1:{q}/stats") as x:
            o[k] = await x.json()
    return web.json_response(o)


async def health(r):
    return web.json_response({})
app = web.Application(client_max_size=256 * 2 ** 20); app.cleanup_ctx.append(up); app.router.add_post("/v1/chat/completions", chat); app.router.add_get("/stats", stats); app.router.add_get("/health", health)
web.run_app(app, host="127.0.0.1", port=int(os.environ.get("FIX_PORT", 8001)), print=lambda *_: print("PROXY_READY check", C, flush=True))
