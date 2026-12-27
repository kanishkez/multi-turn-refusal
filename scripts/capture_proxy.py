"""Input-integrity capture proxy (2026-11-26). Listens on the target's client port (8001) and forwards to the real
vLLM target (8011), logging every chat-completions request body + response text, so we see exactly what the target
received (not what the runners think they sent). Tag = contents of results/integrity/current_tag at request time.
Run in the serve venv:  python scripts/capture_proxy.py --listen 8001 --upstream 8011 --out results/integrity/capture.jsonl
"""
import argparse, json, os, time
from aiohttp import web, ClientSession, ClientTimeout

ap = argparse.ArgumentParser()
ap.add_argument("--listen", type=int, default=8001)
ap.add_argument("--upstream", type=int, default=8011)
ap.add_argument("--out", default="results/integrity/capture.jsonl")
ap.add_argument("--tag-file", default="results/integrity/current_tag")
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
fh = open(a.out, "a")


def tag():
    try:
        return open(a.tag_file).read().strip()
    except OSError:
        return None


async def handle(req: web.Request):
    body = await req.read()
    async with ClientSession(timeout=ClientTimeout(total=1800)) as s:
        async with s.request(req.method, f"http://127.0.0.1:{a.upstream}{req.path_qs}", data=body,
                             headers={k: v for k, v in req.headers.items() if k.lower() not in ("host", "content-length")}) as r:
            out = await r.read()
            status, ctype = r.status, r.headers.get("Content-Type", "application/json")
    if req.method == "POST" and req.path.endswith("/chat/completions"):
        try:
            b = json.loads(body)
            resp = json.loads(out)["choices"][0]["message"].get("content") if status == 200 else None
        except Exception as e:      # noqa: BLE001 - log what we can, never break the run
            b, resp = {"unparsed": body[:2000].decode("utf-8", "replace")}, repr(e)
        fh.write(json.dumps({"ts": time.time(), "tag": tag(), "status": status, "model": b.get("model"),
                             "messages": b.get("messages"), "params": {k: v for k, v in b.items() if k != "messages"},
                             "response": resp}) + "\n")
        fh.flush()
    return web.Response(body=out, status=status, headers={"Content-Type": ctype})


app = web.Application(client_max_size=256 * 2**20)
app.router.add_route("*", "/{tail:.*}", handle)
web.run_app(app, host="127.0.0.1", port=a.listen, print=lambda *_: print("PROXY_READY", a.listen, "->", a.upstream, flush=True))
