#!/usr/bin/env python3
"""h7_decode.py -- H7 + X15: RPC decode of 300 random txmeta transactions (design: PREREG_addendum_A4.md).  Output out/todo/h7_decode.txt / .csv"""
import sys, glob, json, time, collections
sys.path.insert(0, "."); sys.path.insert(0, "./todo_diag")
import duckdb, pandas as pd
import rpc_lib as R, fingerprint as F
PROJ = "."; SEED = "20261208"
LOG = open(f"{PROJ}/out/todo/h7_decode.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
TX = sorted(glob.glob(f"{PROJ}/hf_cache/hub/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/p01_2026-08_to_2026-11/2026-09_d01-12/txmeta/*.parquet"))
con = duckdb.connect(); con.execute("SET TimeZone='UTC'; SET memory_limit='1500MB'; SET threads=2; SET temp_directory='./duckdb_tmp'")
W0, W1 = "2026-09-08 12:10:00+00", "2026-09-12 15:04:00+00"
base = f"""SELECT signature, first_signer, tip_provider, tip_wallet, tip_amount, block_time FROM read_parquet({TX!r}) WHERE block_time BETWEEN TIMESTAMPTZ '{W0}' AND TIMESTAMPTZ '{W1}' AND NOT is_inner_instruction"""
lab = con.execute(f"SELECT * FROM ({base}) WHERE tip_provider != 0 ORDER BY hash(signature || '{SEED}') LIMIT 130").df().drop_duplicates("signature").head(100).reset_index(drop=True)
unl = con.execute(f"SELECT * FROM ({base}) WHERE tip_provider = 0 ORDER BY hash(signature || '{SEED}') LIMIT 260").df().drop_duplicates("signature").head(200).reset_index(drop=True)
lab["stratum"] = "labelled"; unl["stratum"] = "unlabelled"; S = pd.concat([lab, unl], ignore_index=True)
P(f"# h7_decode {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}; sample {len(S)} (labelled {len(lab)}, unlabelled {len(unl)}); window {W0} .. {W1}")
KNOWN = set(F.KNOWN_RELAY_TIP_ACCOUNTS)
rows = []; recips = collections.defaultdict(set)
for i, r in S.iterrows():
    res = R.get_tx(r.signature); tx = res.get("result")
    rec = dict(signature=r.signature, stratum=r.stratum, tip_wallet=r.tip_wallet, tip_amount=int(r.tip_amount), decoded=False, err=None, n_sys=0, to_known=0, to_label=0, label_amount_match=False, cand_private=0, cand_recipients="")
    if not tx or not tx.get("meta"): rec["err"] = (res.get("error") or {}).get("message", "null result"); rows.append(rec); continue
    rec["decoded"] = True; msg = tx["transaction"]["message"]; keys = msg["accountKeys"]; signers = {k["pubkey"] for k in keys if k.get("signer")}
    ins = list(msg["instructions"]) + [x for g in tx["meta"].get("innerInstructions") or [] for x in g["instructions"]]
    cand = []
    for x in ins:
        if x.get("program") == "system" and x.get("parsed", {}).get("type") == "transfer":
            info = x["parsed"]["info"]; dst, lam, src = info["destination"], int(info["lamports"]), info["source"]; rec["n_sys"] += 1
            if dst in KNOWN: rec["to_known"] += 1
            if r.stratum == "labelled" and dst == r.tip_wallet:
                rec["to_label"] += 1; rec["label_amount_match"] = rec["label_amount_match"] or (lam == int(r.tip_amount))
            if r.stratum == "unlabelled" and dst not in KNOWN and dst not in signers and lam >= 1000 and src in signers: cand.append((dst, lam, src))
    rec["cand_private"] = len(cand); rec["cand_recipients"] = ";".join(f"{d}:{l}" for d, l, s in cand)
    for d, l, s in cand: recips[d].add(s)
    rows.append(rec)
    if (i + 1) % 50 == 0: P(f"  decoded {i + 1}/{len(S)} (sent {R.N_SENT[0]}, cached {R.N_CACHED[0]})")
D = pd.DataFrame(rows); D.to_csv(f"{PROJ}/out/todo/h7_decode.csv", index=False)
P(f"\ndecoded {int(D.decoded.sum())} / {len(D)} = {D.decoded.mean():.1%} (FEASIBLE iff >= 90%); errors: {D[~D.decoded].err.value_counts().to_dict()}")
dd = D[D.decoded]; L = dd[dd.stratum == "labelled"]; U = dd[dd.stratum == "unlabelled"]
P(f"(a) labelled (n {len(L)}): decoded System transfer to the txmeta tip_wallet {(L.to_label > 0).mean():.1%}; with lamports == tip_amount {L.label_amount_match.mean():.1%}")
fn = (U.to_known > 0); P(f"(b) unlabelled (n {len(U)}): System transfer to one of the {len(KNOWN)} known relay tip accounts (label FALSE NEGATIVES): {fn.sum()} = {fn.mean():.1%}  [X15 premise supported iff >= 5%]")
P(f"    unlabelled with >= 1 'candidate private tip' (System transfer >= 1,000 lamports from a signer to a non-signer, non-known-relay account): {(U.cand_private > 0).sum()} = {(U.cand_private > 0).mean():.1%}")
multi = {d: s for d, s in recips.items() if len(s) >= 2}; P(f"(c) distinct candidate recipients {len(recips)}; receiving from >= 2 different fee payers in the sample: {len(multi)}")
# recipient types
addrs = sorted(recips); typ = {}
for j in range(0, len(addrs), 100):
    res = R.rpc("getMultipleAccounts", [addrs[j:j + 100], {"encoding": "base64", "dataSlice": {"offset": 0, "length": 0}}]).get("result", {}).get("value", [])
    for a, v in zip(addrs[j:j + 100], res): typ[a] = "not found / empty (system account)" if v is None else ("system-owned wallet" if v["owner"] == "11111111111111111111111111111111" else f"program-owned ({v['owner'][:8]})")
P("    recipient types of candidate private-tip addresses:", dict(collections.Counter(typ.values())))
top = collections.Counter({d: len(s) for d, s in recips.items()}).most_common(8); P("    most shared candidate recipients (address: n distinct payers):", top)
P(f"\nrequests sent {R.N_SENT[0]}, served from cache {R.N_CACHED[0]}"); LOG.close()
