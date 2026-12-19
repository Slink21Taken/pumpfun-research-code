#!/usr/bin/env python3
"""
idea26_lib.py -- helpers for idea #26 (platform-comparative launch-time concentration).
Pure-python, no extra dependencies: base58, ed25519 on-curve test, associated-token-account (PDA) derivation,
per-launch early-buy concentration metrics, first-seen launch heuristic, Cliff's delta, Benjamini-Hochberg.
"""
import hashlib
import math
import numpy as np

B58A = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
B58I = {c: i for i, c in enumerate(B58A)}
P25519 = 2 ** 255 - 19
D25519 = (-121665 * pow(121666, P25519 - 2, P25519)) % P25519

WSOL = "So11111111111111111111111111111111111111112"
ATA_PROGRAM = "ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL"
TOKEN_PROGRAM = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
TOKEN_2022 = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"


def b58dec(s):
    n = 0
    for ch in s:
        n = n * 58 + B58I[ch]
    body = n.to_bytes((n.bit_length() + 7) // 8, "big") if n else b""
    pad = len(s) - len(s.lstrip("1"))
    return b"\x00" * pad + body


def b58enc(b):
    n = int.from_bytes(b, "big")
    out = ""
    while n:
        n, r = divmod(n, 58)
        out = B58A[r] + out
    pad = len(b) - len(b.lstrip(b"\x00"))
    return "1" * pad + out


def on_curve(b32):
    """True iff the 32 bytes decompress to an ed25519 point (same rule as curve25519-dalek: high bit ignored, y reduced mod p)."""
    y = (int.from_bytes(b32, "little") & ((1 << 255) - 1)) % P25519
    u = (y * y - 1) % P25519
    v = (D25519 * y * y + 1) % P25519
    if v == 0:
        return False
    r = (u * pow(v, P25519 - 2, P25519)) % P25519
    if r == 0:
        return True
    return pow(r, (P25519 - 1) // 2, P25519) == 1


def find_pda(seeds, program):
    for bump in range(255, -1, -1):
        h = hashlib.sha256(b"".join(seeds) + bytes([bump]) + program + b"ProgramDerivedAddress").digest()
        if not on_curve(h):
            return h
    raise ValueError("no bump found")


_ATA_CACHE = {}


def ata(owner_b58, mint_b58, token_program_b58=TOKEN_PROGRAM):
    k = (owner_b58, mint_b58, token_program_b58)
    r = _ATA_CACHE.get(k)
    if r is None:
        r = b58enc(find_pda([b58dec(owner_b58), b58dec(token_program_b58), b58dec(mint_b58)], b58dec(ATA_PROGRAM)))
        _ATA_CACHE[k] = r
    return r


def early_buy_metrics(slots, wallets, amounts, creator=None):
    """Concentration of SOL spend over one launch's buys (inputs already restricted to the first K buys, in order).
    Returns dict: n_buys, n_buyers, top1_share, top3_share, hhi, span_slots, modal_slot_share, creator_share."""
    amounts = np.asarray(amounts, dtype=float)
    n = len(amounts)
    tot = amounts.sum()
    if n == 0 or tot <= 0:
        return None
    spend = {}
    for w, a in zip(wallets, amounts):
        spend[w] = spend.get(w, 0.0) + a
    sh = np.array(sorted(spend.values(), reverse=True)) / tot
    sl = np.asarray(slots)
    _, cnt = np.unique(sl, return_counts=True)
    return {
        "n_buys": n,
        "n_buyers": len(spend),
        "top1_share": float(sh[0]),
        "top3_share": float(sh[:3].sum()),
        "hhi": float((sh ** 2).sum()),
        "span_slots": int(sl.max() - sl.min()),
        "modal_slot_share": float(cnt.max() / n),
        "creator_share": float(spend.get(creator, 0.0) / tot) if creator is not None else float("nan"),
    }


def cliffs_delta(x, y):
    """Cliff's delta = P(x>y) - P(x<y) via ranks (O(n log n))."""
    from scipy.stats import rankdata
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n1, n2 = len(x), len(y)
    r = rankdata(np.concatenate([x, y]))
    u1 = r[:n1].sum() - n1 * (n1 + 1) / 2.0
    return 2.0 * u1 / (n1 * n2) - 1.0


def bh(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank_from_end, i in enumerate(order[::-1]):
        rank = n - rank_from_end
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


def first_seen_launches(events, burn_in_end):
    """events: iterable of (pool, t) in any order. A pool is a 'detected launch' if its first observed event is >= burn_in_end.
    Returns {pool: first_t}. (Left-censoring heuristic for platforms without an init event.)"""
    first = {}
    for p, t in events:
        if p not in first or t < first[p]:
            first[p] = t
    return {p: t for p, t in first.items() if t >= burn_in_end}


# ---------------------------------------------------------------------------------------------------------------
# Meteora DBC swap direction from account addresses (the instruction payload carries no explicit direction)
# ---------------------------------------------------------------------------------------------------------------
import base64 as _b64

WSOL_B64 = _b64.b64encode(b58dec(WSOL)).decode()
TOKEN_PROGRAM_B64 = _b64.b64encode(b58dec(TOKEN_PROGRAM)).decode()
_ATAB64 = {}


def ata_b64(owner_b58, mint_b64, prog_b64):
    """base64 of the associated-token-account address of (owner, mint, token program); mint/program given as base64 (raw payload form)."""
    k = (owner_b58, mint_b64, prog_b64)
    r = _ATAB64.get(k)
    if r is None:
        pda = find_pda([b58dec(owner_b58), _b64.b64decode(prog_b64), _b64.b64decode(mint_b64)], b58dec(ATA_PROGRAM))
        r = _b64.b64encode(pda).decode()
        _ATAB64[k] = r
    return r


def classify_dir(trader_b58, base_b64, prog_b64, in_b64, out_b64):
    """'buy' if the trader's base-token ATA is the OUTPUT account, 'sell' if it is the INPUT account;
    fallback: input == trader's wSOL ATA -> 'buy'; else 'unk' (non-ATA / temporary accounts)."""
    a = ata_b64(trader_b58, base_b64, prog_b64)
    if out_b64 == a:
        return "buy"
    if in_b64 == a:
        return "sell"
    if in_b64 == ata_b64(trader_b58, WSOL_B64, TOKEN_PROGRAM_B64):
        return "buy"
    return "unk"
