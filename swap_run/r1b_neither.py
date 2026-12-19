#!/usr/bin/env python3
"""r1b_neither.py -- 20.2 R1 follow-up (descriptive): what are the movements with neither a trade row nor a swap row?  Uses the cached getTransaction responses of T10."""
import sys; sys.path[:0] = ["./claims_suite", "./todo_diag"]; import swap_lib as L, pandas as pd, rpc_lib as R, re
P = L.Log(f"{L.OUT}/r1b_neither.txt"); D = pd.read_csv(f"{L.OUT}/r1_t10_classified.csv"); D = D[D.cls == "neither"]; PUMP = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"; AMM = "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA"; out = []
for r in D.itertuples():
    t = R.get_tx(r.signature).get("result") or {}; m = t.get("meta") or {}; logs = m.get("logMessages") or []; prog = {x.split()[1] for x in logs if x.startswith("Program ") and " invoke " in x}; ins = [x.split("Instruction: ")[1] for x in logs if "Instruction: " in x]
    d = [b for b in (m.get("postTokenBalances") or []) if b["mint"] == r.mint]; out.append({"wallet": r.wallet[:6], "delta": r.delta, "pump": PUMP in prog, "amm": AMM in prog, "ins": ",".join(dict.fromkeys(ins))[:90], "owners": len({b.get("owner") for b in d}), "fee_payer_is_wallet": (t.get("transaction", {}).get("message", {}).get("accountKeys", [{}])[0] or {}).get("pubkey") == r.wallet if t else None, "slot": t.get("slot")})
O = pd.DataFrame(out); P(O.to_string(index=False)); P("invokes pump / AMM / none:", int(O.pump.sum()), int((O.amm & ~O.pump).sum()), int((~O.pump & ~O.amm).sum())); P("requests sent", R.N_SENT[0])
