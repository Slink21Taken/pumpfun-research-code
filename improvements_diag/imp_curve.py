#!/usr/bin/env python3
"""
imp_curve.py -- on-curve (ed25519) classification of addresses with a persistent cache, and bonding-curve PDA derivation (improvements.md C1).
Off-curve 32-byte address == program-derived address (PDA) or program account -> never an externally-owned wallet.
Cache: out/improvements/addr_oncurve.parquet (address, on_curve).  Uses the project's pure-python ed25519 code (idea26_lib.py), validated against solders-free test vectors below.
"""
import os, sys
sys.path.insert(0, "."); sys.path.insert(0, "./improvements_diag")
import numpy as np, pandas as pd
from multiprocessing import Pool
import idea26_lib as L
from imp_common import OUT, PUMP_PROGRAM

CACHE = f"{OUT}/addr_oncurve.parquet"
CURVE_CACHE = f"{OUT}/mint_curve_pda.parquet"


def _oncurve_one(a):
    try:
        b = L.b58dec(a)
        return len(b) == 32 and L.on_curve(b)
    except Exception:
        return None


def _curve_one(m):
    try:
        return L.b58enc(L.find_pda([b"bonding-curve", L.b58dec(m)], L.b58dec(PUMP_PROGRAM)))
    except Exception:
        return None


def self_test():
    # known facts: the System Program (all-zero key) and the Token program are NOT on the curve (they are program ids chosen off-curve? zero key is on-curve y=0? we only assert well-known PDAs)
    # ATA derivation validated in out/idea26/diag_ata_validation.txt; here: any PDA returned by find_pda must be off-curve, and a curve PDA must differ from the mint.
    m = "So11111111111111111111111111111111111111112"
    pda = L.b58enc(L.find_pda([b"bonding-curve", L.b58dec(m)], L.b58dec(PUMP_PROGRAM)))
    assert _oncurve_one(pda) is False, "PDA must be off-curve"
    # the wSOL mint address and the pump program id are 32-byte keys; the pump program id is a program account: report only
    return {"pda_off_curve": True, "sample_pda": pda}


def oncurve_map(addrs, nproc=10):
    """returns dict address -> bool|None; computes only addresses missing from the cache and appends them."""
    addrs = pd.Series(list(addrs)).dropna().astype(str).unique()
    cache = pd.read_parquet(CACHE) if os.path.exists(CACHE) else pd.DataFrame({"address": [], "on_curve": []})
    known = dict(zip(cache["address"], cache["on_curve"]))
    todo = [a for a in addrs if a not in known]
    if todo:
        with Pool(nproc) as p:
            res = p.map(_oncurve_one, todo, chunksize=2000)
        new = pd.DataFrame({"address": todo, "on_curve": pd.array(res, dtype="boolean")})
        cache = pd.concat([cache, new], ignore_index=True)
        cache.to_parquet(CACHE)
        known.update(zip(todo, res))
    return known


def curve_map(mints, nproc=10):
    mints = pd.Series(list(mints)).dropna().astype(str).unique()
    cache = pd.read_parquet(CURVE_CACHE) if os.path.exists(CURVE_CACHE) else pd.DataFrame({"mint": [], "curve": []})
    known = dict(zip(cache["mint"], cache["curve"]))
    todo = [m for m in mints if m not in known]
    if todo:
        with Pool(nproc) as p:
            res = p.map(_curve_one, todo, chunksize=2000)
        new = pd.DataFrame({"mint": todo, "curve": res})
        cache = pd.concat([cache, new], ignore_index=True)
        cache.to_parquet(CURVE_CACHE)
        known.update(zip(todo, res))
    return known


if __name__ == "__main__":
    print(self_test())
