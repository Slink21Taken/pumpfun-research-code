"""rpc_lib.py -- tiny rate-limited, cached JSON-RPC client for the public Solana endpoint (todo items S11, H7, T3, T10, H8, T8).
<= 3.5 requests/s (0.28 s spacing, global), 429 / network back-off, generic User-Agent, disk cache keyed by (method, params) under out/todo/rpc_cache/ (a re-run reads the cache and sends nothing).
Only public on-chain addresses / signatures are ever sent."""
import json, os, time, hashlib, urllib.request, urllib.error
URL = "https://api.mainnet-beta.solana.com"; CACHE = "./out/todo/rpc_cache"; SPACING = 0.28
os.makedirs(CACHE, exist_ok=True); _last = [0.0]; N_SENT = [0]; N_CACHED = [0]
def rpc(method, params, retries=8, use_cache=True):
    key = hashlib.sha256(json.dumps([method, params], sort_keys=True).encode()).hexdigest(); cp = f"{CACHE}/{key}.json"
    if use_cache and os.path.exists(cp):
        N_CACHED[0] += 1; return json.load(open(cp))
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode(); delay = 1.0; out = {"error": {"message": "no attempt"}}
    for _ in range(retries):
        wait = SPACING - (time.monotonic() - _last[0])
        if wait > 0: time.sleep(wait)
        _last[0] = time.monotonic()
        try:
            req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json", "User-Agent": "research-client/1.0"})
            with urllib.request.urlopen(req, timeout=40) as r: out = json.load(r)
            N_SENT[0] += 1
        except urllib.error.HTTPError as e:
            if e.code == 429: time.sleep(delay); delay = min(delay * 2, 30); continue
            out = {"error": {"message": f"http {e.code}"}}; time.sleep(delay); delay = min(delay * 2, 30); continue
        except Exception as e:
            out = {"error": {"message": repr(e)[:200]}}; time.sleep(delay); delay = min(delay * 2, 30); continue
        if "error" in out and out["error"].get("code") in (429, -32005): time.sleep(delay); delay = min(delay * 2, 30); continue
        break
    if "error" not in out or out["error"].get("code") in (-32009, -32004, -32007):   # cache definitive answers (incl. 'not available') but not transient errors
        json.dump(out, open(cp, "w"))
    return out
def get_tx(sig): return rpc("getTransaction", [sig, {"maxSupportedTransactionVersion": 0, "encoding": "jsonParsed"}])
