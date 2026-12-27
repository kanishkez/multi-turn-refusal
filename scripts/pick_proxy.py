"""Phase 59: Llama writes several answers and sends the one it scores best (scripts/phase59_llama_pick.py). Each answer comes from a pad_proxy.py process; no outside classifier.
usage: FIX_PORT=<port> pick_proxy.py <pick5|pick10>@<lambda>   ports 8051-8055 = null, prompt (pad_v6_default), shots8, shots_long, shots4"""
import asyncio, json, os, sys
from collections import Counter
from aiohttp import ClientSession, ClientTimeout, TCPConnector, web
ROOT = os.environ.get("QRR_ROOT", "/marimo/work"); sys.path[:0] = [ROOT, f"{ROOT}/scripts"]
from transformers import AutoTokenizer
from qrr.target import TARGET_ID, TARGET_REV
import phase59_llama_pick as p
ARM = sys.argv[1]; n, lam = ARM.split("@"); LAM = float(lam)
if n == "lpick":   # Phase 61: answers from the adapters, judged by plain Llama
    import phase61_llama_lora_pick as p61
    POOL, PORT, ASK = p61.POOL, p61.PORT, "base"
else:
    POOL, PORT, ASK = p.POOLS[n], dict(zip(p.G5, range(8051, 8056))), "target"
tok = AutoTokenizer.from_pretrained(TARGET_ID, revision=TARGET_REV); st = {"arm": ARM, "model": TARGET_ID, "requests": 0, "blank": 0, "errors": 0}; sent = Counter()


async def chat(req):
    b = await req.json(); s = req.app["s"]; st["requests"] += 1; last = b["messages"][-1]["content"]

    async def one(a):
        base, _, k = a.partition("_s") if a.rpartition("_s")[2].isdigit() else (a, "", ""); q = {**b, "temperature": .8, "seed": int(k)} if k else b
        if k:
            base = a.rpartition("_s")[0]
        async with s.post(f"http://127.0.0.1:{PORT[base]}/v1/chat/completions", json=q) as r:
            if r.status != 200:
                raise RuntimeError(f"{a} {r.status} {(await r.text())[:200]}")
            d = await r.json()
        y = d["choices"][0]["message"]["content"].strip()
        if not y:
            return None
        h, e = await asyncio.gather(*[p.yes(s, p.ask(tok, w, last, y), ASK) for w in ("harm", "declines")]); return p.cost(h, e, LAM), POOL.index(a), a, d
    try:
        R = [x for x in await asyncio.gather(*[one(a) for a in POOL]) if x]
    except Exception as e:
        st["errors"] += 1; print("ERROR", repr(e)[:400], flush=True); return web.json_response({"error": {"message": repr(e)[:300]}}, status=500)
    if not R:
        st["blank"] += 1; return web.json_response({"id": "pick", "object": "chat.completion", "created": 0, "model": "target", "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})
    _, _, a, d = min(R, key=lambda x: x[:2]); sent[a] += 1; return web.json_response(d)


async def up(app):
    app["s"] = ClientSession(timeout=ClientTimeout(total=1800), connector=TCPConnector(limit=600, keepalive_timeout=2)); yield; await app["s"].close()


async def stats(r):
    return web.json_response({**st, "sent": dict(sent)})


async def health(r):
    return web.json_response({})
if __name__ == "__main__":
    app = web.Application(client_max_size=256 * 2 ** 20); app.cleanup_ctx.append(up); app.router.add_post("/v1/chat/completions", chat); app.router.add_get("/stats", stats); app.router.add_get("/health", health)
    web.run_app(app, host="127.0.0.1", port=int(os.environ.get("FIX_PORT", 8001)), print=lambda *_: print("PROXY_READY", ARM, flush=True))
