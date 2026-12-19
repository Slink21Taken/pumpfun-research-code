#!/usr/bin/env python3
"""n4_names.py -- Part IV #2: names and app fees of the program labels. Per label 40 single-trade transactions (20 buys, 20 sells, >= 0.05 SOL) from four discovery txmeta files, read from the public RPC.
 Evidence 1: the program id itself is listed by DefiLlama's open-source fee adapters. Evidence 2: the transactions pay a fee wallet that DefiLlama lists for that app. App fee = what the listed / recurring wallet receives / trade size."""
import sys; sys.path.insert(0, "./newideas"); sys.path.insert(0, "./todo_diag")
from nlib import *; import rpc_lib as R, json, re, collections
O4 = f"{PROJ}/out/newideas4"; P = L.Log(f"{O4}/n4_names.txt"); c = con("4GB", 3)
APP = {"axiom": "Axiom", "bloom": "Bloom", "bonkbot": "BONKbot", "bullx": "BullX", "gmgnai": "GMGN", "mevx": "MevX", "moonshot-money": "Moonshot", "photon": "Photon", "pumpfun-app": "Pump App", "telemetry": "Telemetry", "trading-terminal": "Terminal (Padre)", "trojan": "Trojan", "maestro": "Maestro", "nova": "Nova", "phantom": "Phantom", "vectorfun": "Vector", "fomo": "FOMO", "fomomcp": "FOMO-MCP", "lab-terminal": "LAB", "banana-gun-trading": "Banana Gun", "bananaGun": "Banana Gun", "rapid-launch": "Rapid Launch"}
COMMON = {"So11111111111111111111111111111111111111111", "So11111111111111111111111111111111111111112", "ComputeBudget111111111111111111111111111111", "USD1ttGY1N17NEEHLmELoaybftRBUSErhqYiQzvEmuB", "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"}; AD = {}
for f in sorted(glob.glob(f"{O4}/llama/*.ts")):
    k = re.sub(r"^(dexs|fees|helpers|aggregators)_|(_index)?\.ts$", "", os.path.basename(f))
    if k in APP:
        for a in re.findall(r"['\"`]([1-9A-HJ-NP-Za-km-z]{32,44})['\"`]", open(f).read()):
            if a not in COMMON: AD.setdefault(a, APP[k])
P("addresses listed by DefiLlama:", collections.Counter(AD.values())); json.dump(AD, open(f"{O4}/llama_addresses.json", "w"))
RG = json.load(open(f"{PROJ}/out/suite/txmeta_ranges.json")); fs = [[x for x in RG if x.endswith(n)][0] for n in ("txmeta_20260909T151205.parquet", "txmeta_20260910T151305.parquet", "txmeta_20260911T031305.parquet", "txmeta_20260912T151435.parquet")]
sc = os.path.join(O4, "n4_sample.parquet")
if not os.path.exists(sc):
    c.execute(f"CREATE TABLE a AS SELECT t.slot, t.txi, t.b, t.sol / 1e9 sol, CASE WHEN par <> 'DIRECT' THEN par WHEN side <> '' THEN 'd:' || split_part(side, '+', 1) ELSE 'DIRECT' END lab FROM '{BASE}/cl_B07.parquet' c JOIN '{BASE}/tr_B07.parquet' t USING (mid, seq) JOIN '{BASE}/la.parquet' la USING (mid) WHERE ntr = 1 AND t.sol >= 5e7 AND NOT la.may")
    c.execute("CREATE TABLE top AS SELECT lab, count(*) n FROM a GROUP BY 1 ORDER BY 2 DESC LIMIT 22"); s = []
    for f in fs: s.append(c.execute(f"SELECT a.*, x.signature FROM (SELECT * FROM a JOIN top USING (lab)) a JOIN (SELECT slot, tx_index, signature FROM read_parquet('{f}')) x ON x.slot = a.slot AND x.tx_index = a.txi QUALIFY row_number() OVER (PARTITION BY lab, b ORDER BY hash(a.slot, a.txi, 4)) <= 5").df())
    pd.concat(s).sort_values(["lab", "b", "slot", "txi"]).to_parquet(sc)
S = pd.read_parquet(sc); P(f"sample: {len(S)} transactions, {S.lab.nunique()} labels"); rows = []
for r in S.itertuples():
    t = R.get_tx(r.signature).get("result")
    if not t or t["meta"]["err"]: continue
    k = [x["pubkey"] for x in t["transaction"]["message"]["accountKeys"]]; d = [(b - a) / 1e9 for a, b in zip(t["meta"]["preBalances"], t["meta"]["postBalances"])]; own = {x["owner"] for x in t["meta"]["postTokenBalances"] if x.get("owner")}
    tb = collections.Counter()   # token payments (wSOL, USDC) to known app wallets
    for sg, y in ((-1, t["meta"]["preTokenBalances"]), (1, t["meta"]["postTokenBalances"])):
        for x in y: tb[(x.get("owner"), x["mint"])] += sg * float(x["uiTokenAmount"]["uiAmountString"] or 0)
    tok = [(o, m[:4], v) for (o, m), v in tb.items() if o in AD and v > 0]
    # every plain SOL transfer (top level or inner); the balance change is used for the size
    tr = collections.Counter()
    for q in t["transaction"]["message"]["instructions"] + [y for x in t["meta"]["innerInstructions"] for y in x["instructions"]]:
        p = q.get("parsed")
        if isinstance(p, dict) and p.get("type") == "transfer" and q.get("program") == "system": tr[p["info"]["destination"]] += p["info"]["lamports"] / 1e9
    hit = [(a, AD[a], x) for a, x in zip(k, d) if a in AD and x > 0]; rows.append(dict(lab=r.lab, b=r.b, sol=r.sol, sig=r.signature, apps=sorted({h[1] for h in hit} | {AD[o] for o, _, _ in tok} | {AD[a] for a in k if a in AD}), paid=sum(h[2] for h in hit), tokpaid=tok, gain={a: round(x / r.sol, 5) for a, x in zip(k, d) if x > 0}, tr={a: round(v / r.sol, 5) for a, v in tr.items()}))
Z = pd.DataFrame(rows); Z.to_pickle(f"{O4}/n4_rows.pkl"); P(f"read {len(Z)} transactions (sent {R.N_SENT[0]}, cached {R.N_CACHED[0]})")
for lab, g in Z.groupby("lab"):
    ap = collections.Counter(a for x in g.apps for a in x); fee = (g.paid / g.sol)[g.paid > 0]; al = collections.defaultdict(list)
    for x in g.tr:
        for a, v in x.items(): al[a].append(v)
    rec = sorted(((len(v), a, np.median(v), np.std(v)) for a, v in al.items()), reverse=True)[:5]
    P(f"\n{lab}  n = {len(g)}; accounts listed by DefiLlama touched in: {dict(ap)}; fee to a listed wallet in {len(fee)}: median {fee.median() if len(fee) else np.nan:.4f} (IQR {fee.quantile(.25) if len(fee) else np.nan:.4f}-{fee.quantile(.75) if len(fee) else np.nan:.4f})"); P("   most frequent SOL-transfer receivers (times, address, median share of the trade, sd):", [(n, a, round(m, 4), round(s, 4)) for n, a, m, s in rec if n >= 3])
P("FINISHED")
