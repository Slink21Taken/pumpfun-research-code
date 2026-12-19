"""x_boost.py -- what is the single-use wallet that buys 17.58 SOL in (almost) every pool right after graduation?  Discovery block B07 (and its frequency per block)."""
from nlib import *
P=Log("x_boost"); c=con("4GB"); b="B07"; a,z=bw(b)
rf=[f"{X}/rows/{os.path.basename(f)}" for f,(x,y) in L.ranges("swap").items() if y>=L.ts(L.WIN[b][0]) and x<=L.ts(L.WIN[b][1])+pd.Timedelta(hours=25)]
c.execute(f"CREATE TABLE g AS SELECT mid,pid,g,gslot,may,cwid,g-ct<=1000 inst, trigw FROM '{BASE}/gd_{b}.parquet'")
c.execute(f"CREATE TABLE r AS SELECT g.mid, g.may, r.slot-g.gslot ds, r.t-g.g dt, coalesce(tx_index,0) x, wid, buy, qa/1e9 q, ta/1e12 ta, net_sol, is_atomic FROM read_parquet({rf!r}) r JOIN g USING(pid) WHERE r.t<=g.g+86400000")
c.execute("CREATE TABLE w AS SELECT mid, any_value(may) may, wid, sum(q) FILTER(WHERE buy) b, sum(q) FILTER(WHERE NOT buy) s, count(*) FILTER(WHERE buy) nb, count(*) n, min(dt) d0, max(dt) FILTER(WHERE buy) d1, min(ds) ds0 FROM r GROUP BY 1,3")
c.execute("CREATE TABLE f AS SELECT * FROM w WHERE round(b*100)=1758")
P(c.execute("SELECT may, count(*) n, count(DISTINCT mid) pools, count(DISTINCT wid) wallets, min(b), max(b), median(nb), min(nb), max(nb), median(d0)/1000 d0, median(d1)/1000 d1, sum((s>0)::INT) sold, quantile_cont(ds0,[.05,.5,.95]) FROM f GROUP BY 1").df().to_string())
P("pools by stratum", c.execute("SELECT may, inst, count(*) n, avg((mid IN (SELECT mid FROM f))::INT) sh FROM g GROUP BY 1,2").df().to_string())
w,m=c.execute("SELECT wid, mid FROM f WHERE NOT may AND nb=29 ORDER BY hash(mid) LIMIT 1").fetchall()[0]
P(c.execute(f"SELECT ds, x, dt, buy, q, ta, net_sol, is_atomic FROM r WHERE mid={m} AND wid={w} ORDER BY ds,x").df().to_string())
P("addresses", c.execute(f"SELECT w.wallet, f.mid, l.mint FROM f JOIN '{X}/wallets.parquet' w USING(wid) JOIN '{BASE}/la.parquet' l USING(mid) WHERE NOT f.may ORDER BY hash(f.mid) LIMIT 4").fetchall())
P("repeated wallets", c.execute("SELECT np, count(*) FROM (SELECT wid, count(*) np FROM w WHERE wid IN (SELECT wid FROM f) GROUP BY 1) GROUP BY 1 ORDER BY 1 LIMIT 6").fetchall())
P("on-curve?", c.execute(f"SELECT * FROM '{X}/addr_oncurve_y5.parquet' LIMIT 2").df().to_string())
