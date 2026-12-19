#!/usr/bin/env python3
"""i_b_winrate.py <window...> -- 20.5 ib: the text of todo_diag/w2_imp20.py with its file lists, window and PumpSwap source replaced (pool prices from the compact extract); one sub-run per window, output out/swap_run/ib_<W>.txt, summary i_b_winrate.csv."""
import sys; sys.path.insert(0, "./swap_run"); from i_lib import *; SRC = open(f"{L.PROJ}/todo_diag/w2_imp20.py").read()
def sub(s, a, b): assert s.count(a) == 1, (a[:70], s.count(a)); return s.replace(a, b)
S0 = SRC.index('if mode == "SEP":'); S1 = SRC.index("keep = []"); s = SRC[:S0] + "from i_lib import L as _L, rows as _rows, POOLS as _P\nW0, W1 = _L.WIN[mode]; trf = _L.files('trade', W0, (pd.Timestamp(W1) + pd.Timedelta(hours=2)).strftime(_L.F)); gr = _L.files('graduate', '2026-08-01', '2026-12-01'); cr = _L.files('create', '2026-08-01', '2026-12-01')\n" + SRC[S1:]
s = sub(s, 'open(f"{PROJ}/out/todo/{n}.txt", "w")', 'open(f"{PROJ}/out/swap_run/{n}.txt", "w")'); s = sub(s, 'SET memory_limit=\'4GB\'; SET threads=4', "SET memory_limit='4GB'; SET threads=3"); a = s.index('con.execute(f"""CREATE TABLE ps_raw'); b = s.index('n = con.execute("SELECT count(*), count(DISTINCT mint), min(block_time), max(block_time) FROM ps")')
s = s[:a] + """_z = (pd.Timestamp(W1) + pd.Timedelta(hours=24)).strftime(_L.F)
con.execute(f"CREATE TABLE ps AS SELECT p.mint, make_timestamptz(r.t * 1000) block_time, qa::DOUBLE / ta price FROM read_parquet({_rows(W0, _z)!r}) r JOIN {_P} p USING (pid) JOIN gmints g ON g.mint = p.mint WHERE p.quote_mint = '{WS}' AND ta > 0 AND qa > 0 AND r.t >= epoch_ms(TIMESTAMPTZ '{W0}')")
""" + s[b:]; s = sub(s, 't = _T(f"w2_imp20_{mode}")', 't = _T(f"ib_{mode}")'); P = L.Log(f"{O}/i_b_winrate.txt"); R = []
for w in (sys.argv[1:] or ["SEP"] + B):
    g = {"__name__": "__main__"}; sys.argv = ["w2_imp20", w]; exec(compile(s, "w2_imp20.py", "exec"), g); un = g["un"]; R.append({"window": w, "unresolved_on_curve": un[0], "of_them_on_graduates": un[1] / un[0], "post_curve": g["logc"], "post_pool": g["logm"], "pre_curve": g["nomod"], "pre_pool": g["mod"]}); g["con"].close(); pd.DataFrame(R).to_csv(f"{O}/i_b_winrate.csv", index=False); P({k: (round(v, 4) if isinstance(v, float) else v) for k, v in R[-1].items()})
P("FINISHED")
