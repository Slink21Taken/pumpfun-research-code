#!/usr/bin/env python3
"""step3/p2_chain.py -- Round 5 step 3, PICK 2 (amendment A3): chain truth for #14 (creator self-buy inside the create transaction) and #18 (Buy / Sell inside the graduation transaction), plus a decode check of the
corpus trade rows, on the sample drawn (and hashed) by p2_draw.py.  Public RPC via todo_diag/rpc_lib.rpc (<= 3.5 req/s, disk cache, generic User-Agent), getTransaction jsonParsed, maxSupportedTransactionVersion 1 (D39).
Chain labels: pump instruction names from the log stack ('Program <PUMP> invoke' ... 'Program log: Instruction: <name>' while PUMP is the innermost running program);
  #14 = a Buy* name AND the creator's token balance of the mint increases (post - pre summed over the owner's accounts of that mint; missing = 0);  #18 ANY = a Buy* or Sell* name;  SELL = a Sell* name.
DECODE: per (trade_user, mint) in a sampled signature, sum of +token_amount (is_buy True) / -token_amount (False or NULL) over the corpus rows vs the owner's token-balance change: exact / same sign / mismatch.
AGREEMENT: per label and stratum (Wilson 95%); population estimate = P(disagree | corpus positive) P(pos) + P(disagree | corpus negative) P(neg), class rates from all sampled rows of that class, P(pos) = the block's corpus rate.
PASS (section 16): agreement >= 99% per label; every disagreement listed with slot and whether its 150-slot bin is in the c1g mask.
Output: out/step3/p2_chain.txt, p2_chain_rows.csv, p2_decode.csv."""
import sys, json, time, re
import numpy as np, pandas as pd
sys.path.insert(0, "./step3"); sys.path.insert(0, "./todo_diag")
import common as C, rpc_lib as R
LOG = open(f"{C.OUT}/p2_chain.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
S = pd.read_csv(f"{C.OUT}/p2_draw.csv"); CR = pd.read_csv(f"{C.OUT}/p2_corpus_rows.csv")
MASK = set(pd.read_parquet(f"{C.PROJ}/out/coverage/d1_mask_bins.parquet").bin)
P(f"# p2_chain {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}: {len(S)} sampled transactions, {len(CR)} corpus trade rows in them")
INV = re.compile(r"^Program (\S+) invoke \[\d+\]$"); END = re.compile(r"^Program (\S+) (success|failed)")
def parse(res):
    meta = res["meta"]; names = []; stack = []
    for l in meta.get("logMessages") or []:
        m = INV.match(l)
        if m: stack.append(m.group(1)); continue
        m = END.match(l)
        if m and stack: stack.pop(); continue
        if l.startswith("Program log: Instruction: ") and stack and stack[-1] == C.PUMP: names.append(l[len("Program log: Instruction: "):].strip())
    bal = {}
    for k, sign in (("preTokenBalances", -1), ("postTokenBalances", 1)):
        for b in meta.get(k) or []:
            key = (b.get("owner"), b.get("mint")); bal[key] = bal.get(key, 0) + sign * int(b["uiTokenAmount"]["amount"])
    keys = res["transaction"]["message"]["accountKeys"]; payer = keys[0]["pubkey"] if isinstance(keys[0], dict) else keys[0]
    return names, bal, meta.get("err"), payer
out = []; dec = []; t0 = time.time()
for i, r in enumerate(S.itertuples()):
    resp = R.rpc("getTransaction", [r.signature, {"maxSupportedTransactionVersion": 1, "encoding": "jsonParsed", "commitment": "confirmed"}])
    res = resp.get("result")
    if not res: out.append({**r._asdict(), "status": "unavailable" if "error" not in resp else f"error {resp['error'].get('code')} {str(resp['error'].get('message'))[:60]}"}); continue
    names, bal, err, payer = parse(res)
    rec = {**r._asdict(), "status": "ok", "chain_err": json.dumps(err) if err else "", "payer": payer, "names": "+".join(names), "masked_bin": (int(r.slot) // 150) in MASK}
    if r.kind == "create":
        rec["chain14"] = any(n.startswith("Buy") for n in names) and bal.get((r.creator, r.mint), 0) > 0
        rec["creator_delta"] = bal.get((r.creator, r.mint), 0); rec["payer_is_creator"] = payer == r.creator
    else:
        rec["chain_any"] = any(n.startswith(("Buy", "Sell")) for n in names); rec["chain_sell"] = any(n.startswith("Sell") for n in names)
    out.append(rec)
    g = CR[CR.signature == r.signature].copy()
    if len(g):
        g["signed"] = np.where(g.is_buy == True, g.token_amount, -g.token_amount)
        for (u, m), x in g.groupby(["trade_user", "mint"]):
            ch = bal.get((u, m), 0); cs = int(x.signed.sum())
            dec.append({"block": r.block, "kind": r.kind, "signature": r.signature, "trade_user": u, "mint": m, "rows": len(x), "corpus_delta": cs, "chain_delta": ch,
                        "exact": ch == cs, "same_sign": np.sign(ch) == np.sign(cs), "direction": "buy" if cs > 0 else "sell"})
    if (i + 1) % 100 == 0: P(f"  {i + 1}/{len(S)}  ({time.time() - t0:.0f}s; sent {R.N_SENT[0]}, cached {R.N_CACHED[0]})")
O = pd.DataFrame(out); O.to_csv(f"{C.OUT}/p2_chain_rows.csv", index=False); DC = pd.DataFrame(dec); DC.to_csv(f"{C.OUT}/p2_decode.csv", index=False)
P(f"\nfetched {len(O)}: ok {int((O.status == 'ok').sum())}; not ok {O[O.status != 'ok'].status.value_counts().to_dict()}; RPC sent {R.N_SENT[0]}, from cache {R.N_CACHED[0]}; chain-failed transactions among ok: {int((O.chain_err.fillna('') != '').sum())}")
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return ((c - h) / d, (c + h) / d)
ok = O[O.status == "ok"].copy()
for lab, kind, corp, chain in (("#14 creator self-buy in the create tx", "create", "corpus14", "chain14"), ("#18 ANY trade in the graduation tx", "graduate", "corpus_any", "chain_any"), ("#18 SELL in the graduation tx", "graduate", "corpus_sell", "chain_sell")):
    d = ok[ok.kind == kind].copy(); d["agree"] = d[corp].astype(bool) == d[chain].astype(bool)
    P(f"\n=== {lab}: n {len(d)}")
    P(pd.crosstab([d.block, d.stratum], [d[corp].astype(bool).rename('corpus'), d[chain].astype(bool).rename('chain')]).to_string())
    for st, x in d.groupby("stratum"):
        lo, hi = wilson(int(x.agree.sum()), len(x)); P(f"  stratum {st:16s} agreement {x.agree.sum()}/{len(x)} = {x.agree.mean():.4f}  Wilson [{lo:.4f}, {hi:.4f}]")
    # population estimate per block, then pooled with block population weights
    est = []
    for b, x in d.groupby("block"):
        pop = x.pop_n.iloc[0]; rnd = x[x.stratum == "random"]
        cls = {}
        for c in (True, False):
            y = x[x[corp].astype(bool) == c]; cls[c] = (int((~y.agree).sum()), len(y))
        # corpus positive rate of the block population: random stratum is a simple random sample of the population
        prate = rnd[corp].astype(bool).mean()
        dis = sum((cls[c][0] / cls[c][1] if cls[c][1] else 0.0) * (prate if c else 1 - prate) for c in (True, False))
        est.append({"block": b, "pop": pop, "corpus_pos_rate_random": prate, "dis_pos": f"{cls[True][0]}/{cls[True][1]}", "dis_neg": f"{cls[False][0]}/{cls[False][1]}", "est_agreement": 1 - dis})
    E = pd.DataFrame(est); pooled = float((E.est_agreement * E["pop"]).sum() / E["pop"].sum())
    P(E.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    k = int(d.agree.sum()); lo, hi = wilson(k, len(d))
    P(f"  POOLED population-weighted agreement {pooled:.4f}; raw agreement all sampled {k}/{len(d)} = {k/len(d):.4f} Wilson [{lo:.4f}, {hi:.4f}]  -> {'PASS' if pooled >= 0.99 else 'FAIL'} (rule >= 0.99)")
    dd = d[~d.agree]
    if len(dd): P("  DISAGREEMENTS:\n" + dd[["block", "stratum", "signature", "slot", "block_time", corp, chain, "names", "masked_bin"] + (["creator_delta", "payer_is_creator"] if kind == "create" else [])].to_string(index=False, max_colwidth=50))
P("\n=== DECODE CHECK (corpus trade rows in the sampled transactions vs token-balance changes)")
if len(DC):
    P(f"(trade_user, mint) groups {len(DC)}: exact {int(DC.exact.sum())} ({DC.exact.mean():.4%}), same sign {int(DC.same_sign.sum())} ({DC.same_sign.mean():.4%})")
    P(DC.groupby(["kind", "direction"]).agg(n=("exact", "size"), exact=("exact", "mean"), same_sign=("same_sign", "mean")).to_string())
    bad = DC[~DC.exact]
    if len(bad): P("NOT EXACT:\n" + bad.head(40).to_string(index=False, max_colwidth=46))
LOG.close()
