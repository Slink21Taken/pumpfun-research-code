"""u_lib.py -- shared preparation of the separate analysis (rules: out/separate_analysis/rules.txt).
 mat(kind, blocks) -> (DataFrame of raw rows with 'blk', numpy matrix X, list of column names, list of binary columns)
 Preparation: log1p for amounts / counts / times; robust scaling (median / IQR, fall back to std) INSIDE each block; cap +-8; NULL -> 0 after scaling, plus a missing flag when > 1% NULL.  Binary and one-hot columns unscaled."""
import sys, os, time, json, hashlib; sys.path.insert(0, "./newideas")
import numpy as np, pandas as pd
PROJ = "."; SA = f"{PROJ}/out/separate_analysis"; BASE = f"{PROJ}/out/newideas/base"
SEARCH = ["B01", "B02", "B03", "B04", "B05", "B07"]; CHECK = ["B08", "B09", "B10", "B11", "B12"]
SPEC = {   # column -> 'log' (log1p of max(x, 0)), 'lin' (as is, scaled), 'bin' (0/1 unscaled)
    "s3": {"dev0": "log", "slot0": "log", "nslot0": "log", "t22": "bin", "nlen": "lin", "n0": "log", "h_prev": "log", "nb60": "log", "nw60": "log", "sol60": "log",
           "gmed": "log", "gcv": "lin", "eq60": "lin", "cr_prev": "log", "pda": "bin"},
    "s2": {"npos": "log", "pos_day": "log", "ds_med": "log", "ds_iqr": "log", "pis_med": "lin", "st_med": "log", "st_iqr": "log", "st_dist": "lin", "rnd_sh": "lin", "ho_med": "log", "ho_iqr": "log",
           "nb_mean": "log", "ns_mean": "log", "pool_sh": "lin", "nhours": "log", "q6": "lin"},
    "s1": {"cu": "log", "cup": "log", "pf": "log", "tip": "log", "ntr": "log", "nsig": "log", "sol": "log", "rnd": "bin", "ds": "log", "ks": "log", "rk": "log", "rc": "lin"},
}
ONEHOT = {"s3": [("host", 10)], "s1": [("tp", 8), ("pd", 8)]}
HOUR = {"s3": "hr", "s1": "hr"}
def load(kind, blocks):
    if kind == "s1": d = pd.read_parquet(f"{SA}/s1_B07.parquet"); d["blk"] = "B07"; return d
    return pd.concat([pd.read_parquet(f"{SA}/{kind}_{b}.parquet").assign(blk=b) for b in blocks], ignore_index=True)
def top_values(kind):
    """one-hot vocabularies, fixed on the SEARCH rows (S1: on S1 rows only, so the planted apps' own instructions fall into 'other')"""
    out = {}
    for col, k in ONEHOT.get(kind, []):
        if kind == "s1": d = pd.read_parquet(f"{SA}/s1_B07.parquet", columns=[col, "s1"]); v = d[d.s1][col]
        else: v = load(kind, SEARCH)[col]
        out[col] = [x for x in v.astype(str).value_counts().index[:k]]
    return out
def mat(kind, blocks, d=None, vocab=None):
    d = load(kind, blocks) if d is None else d
    vocab = top_values(kind) if vocab is None else vocab; cols, binc, parts = [], [], []
    for b, g in d.groupby("blk", sort=False):
        M = {}
        for col, how in SPEC[kind].items():
            x = pd.to_numeric(g[col], errors="coerce").astype(float)
            if how == "bin": M[col] = x.fillna(0).to_numpy(); continue
            if how == "log": x = np.log1p(x.clip(lower=0))
            med = np.nanmedian(x); iqr = np.nanpercentile(x, 75) - np.nanpercentile(x, 25); sd = np.nanstd(x); s = iqr if iqr > 0 else (sd if sd > 0 else 1.0)
            z = ((x - med) / s).clip(-8, 8); M[col] = z.fillna(0).to_numpy()
        parts.append(pd.DataFrame(M, index=g.index))
    Z = pd.concat(parts).loc[d.index]
    for col, how in SPEC[kind].items():
        if how == "bin": binc.append(col)
        if d[col].isna().mean() > 0.01: Z[col + "_na"] = d[col].isna().astype(float).to_numpy(); binc.append(col + "_na")
    for col, vals in vocab.items():
        s = d[col].astype(str)
        for v in vals: Z[f"{col}={v}"] = (s == v).astype(float).to_numpy(); binc.append(f"{col}={v}")
        Z[f"{col}=other"] = (~s.isin(vals)).astype(float).to_numpy(); binc.append(f"{col}=other")
    if kind in HOUR:
        h = d[HOUR[kind]].astype(float).to_numpy(); Z["hr_sin"] = np.sin(2 * np.pi * h / 24); Z["hr_cos"] = np.cos(2 * np.pi * h / 24); binc += ["hr_sin", "hr_cos"]
    return d, Z.to_numpy(float), list(Z.columns), binc
class Log:
    def __init__(self, name): self.f = open(f"{SA}/{name}.txt", "a"); self(f"# {name} started {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    def __call__(self, *a):
        s = " ".join(str(x) for x in a); print(s, flush=True); self.f.write(s + "\n"); self.f.flush()
def sha(path): return hashlib.sha256(open(path, "rb").read()).hexdigest()
def wallets(wids):
    import duckdb; c = duckdb.connect(); c.execute("SET memory_limit='3GB'; SET threads=3")
    c.execute("SELECT 1").fetchall(); c.register("q", pd.DataFrame({"wid": np.asarray(list(wids), dtype="int32")}))
    return dict(c.execute(f"SELECT w.wid, w.wallet FROM '{PROJ}/out/swap_extract/wallets.parquet' w JOIN q USING (wid) UNION ALL SELECT x.wid, x.wallet FROM '{BASE}/w_extra.parquet' x JOIN q USING (wid)").fetchall())
