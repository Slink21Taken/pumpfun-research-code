#!/usr/bin/env python3
"""q_sweetspot.py -- quick curiosity diagnostic (no rules, no verdict; user 2026-12-13): is there a 'sweet spot' for graduation (launch hour, weekday, time to graduate),
 and does the size of the initial buying (SOL bought in the creation slot; creator's own buy before 09-12) go with success?
 Launches: normal (not mayhem), SOL-quoted, with curve rows, no collector gap, full 24 h, SOL pool if graduated; all valid blocks.  Outcomes from lab_ (F2): graduated within 24 h
 (instant buyouts = graduated within 1 s, shown apart), outsiders' pooled return (pnl_o / buy_o, group marks), launcher side pooled return, extraction label, 5x pump."""
from nlib import *
P = Log("q_sweetspot"); c = con("4GB", 4)
c.execute(f"""CREATE TABLE l AS SELECT lb, mid, ct, gt, dev0, slot0, dev0 + slot0 cs_buy, nslot0, pnl_o, buy_o, pnl_l, buy_l, ext, pump5, (gt IS NOT NULL AND gt - ct <= 1000) inst, (gt IS NOT NULL AND gt - ct > 1000) grad,
    (gt - ct) / 1000.0 ttg, hour(make_timestamp(ct * 1000)) hr, dayname(make_timestamp(ct * 1000)) dow, lb IN ('B08', 'B09', 'B10', 'B11', 'B12') conf
    FROM read_parquet('{BASE}/lab_B*.parquet') WHERE lb <> 'B06' AND NOT may AND NOT zr AND n_curve > 0 AND msk = 0 AND full24 AND (gt IS NULL OR qsol)""")
P(c.execute("SELECT count(*) launches, sum(grad::INT) graduated, sum(inst::INT) instant_buyouts, round(avg(grad::INT), 4) grad_rate FROM l").df().to_string(index=False))
AGG = """count(*) launches, round(avg(grad::INT) * 100, 2) grad_pct, round(avg(grad::INT) FILTER (WHERE NOT conf) * 100, 2) grad_pct_disc, round(avg(grad::INT) FILTER (WHERE conf) * 100, 2) grad_pct_conf, round(avg(inst::INT) * 100, 2) instant_pct,
    round(sum(pnl_o) FILTER (WHERE NOT inst) / sum(buy_o) FILTER (WHERE NOT inst), 3) outsiders_ret, round(sum(pnl_l) FILTER (WHERE NOT inst) / nullif(sum(buy_l) FILTER (WHERE NOT inst), 0), 3) launcher_side_ret,
    round(avg(ext::INT) FILTER (WHERE NOT inst) * 100, 1) extraction_pct, round(avg(pump5::INT) FILTER (WHERE NOT inst) * 100, 1) pump5x_pct"""
P("\n1. LAUNCH HOUR (UTC)\n" + c.execute(f"SELECT hr, {AGG} FROM l GROUP BY 1 ORDER BY 1").df().to_string(index=False))
h = c.execute("SELECT lb, hr, avg(grad::INT) g, count(*) n FROM l GROUP BY 1, 2").df(); w = h.pivot(index="hr", columns="lb", values="g"); n = h.pivot(index="hr", columns="lb", values="n")
P(f"   is the hour pattern stable?  rank correlation of graduation rate by hour, discovery vs confirmation blocks: {c.execute('SELECT 1').fetchall() and w[[b for b in w if b not in CONF]].mean(1).corr(w[CONF].mean(1), 'spearman'):.2f};  launches per hour vs graduation rate: {n.sum(1).corr(w.mean(1), 'spearman'):.2f}")
P("\n2. WEEKDAY\n" + c.execute(f"SELECT dow, {AGG} FROM l GROUP BY 1 ORDER BY min(isodow(make_timestamp(ct * 1000)))").df().to_string(index=False))
P("\n3. TIME TO GRADUATE (normal graduates only; outcome = outsiders' and launcher side's pooled return in that launch)\n" + c.execute("""SELECT CASE WHEN ttg <= 10 THEN 'a 1-10 s' WHEN ttg <= 60 THEN 'b 10-60 s' WHEN ttg <= 300 THEN 'c 1-5 min' WHEN ttg <= 1800 THEN 'd 5-30 min' WHEN ttg <= 7200 THEN 'e 30 min-2 h' ELSE 'f 2-24 h' END ttg_band,
    count(*) graduates, round(sum(pnl_o) / sum(buy_o), 3) outsiders_ret, round(avg((pnl_o > 0)::INT) * 100, 1) outsiders_net_positive_pct, round(sum(pnl_l) / nullif(sum(buy_l), 0), 3) launcher_side_ret, round(avg(ext::INT) * 100, 1) extraction_pct, round(avg(pump5::INT) * 100, 1) pump5x_pct
    FROM l WHERE grad GROUP BY 1 ORDER BY 1""").df().to_string(index=False))
B = """CASE WHEN {x} = 0 THEN 'a 0' WHEN {x} < .1 THEN 'b < 0.1' WHEN {x} < .5 THEN 'c 0.1-0.5' WHEN {x} < 1 THEN 'd 0.5-1' WHEN {x} < 2 THEN 'e 1-2' WHEN {x} < 5 THEN 'f 2-5' WHEN {x} < 10 THEN 'g 5-10' WHEN {x} < 20 THEN 'h 10-20' ELSE 'i >= 20' END"""
P("\n4. INITIAL BUYING: SOL bought in the creation slot by everyone (launcher + snipers), all blocks\n" + c.execute(f"SELECT {B.format(x='cs_buy')} sol_in_create_slot, {AGG} FROM l GROUP BY 1 ORDER BY 1").df().to_string(index=False))
P("\n5. INITIAL BUYING: creator's own buy in the creation slot, blocks B01-B07 only (before the creator field changed on 09-12)\n" + c.execute(f"SELECT {B.format(x='dev0')} creator_buy, {AGG} FROM l WHERE NOT conf GROUP BY 1 ORDER BY 1").df().to_string(index=False))
P("\n6. NUMBER OF OTHER WALLETS BUYING IN THE CREATION SLOT\n" + c.execute(f"SELECT CASE WHEN nslot0 >= 10 THEN 10 ELSE nslot0 END other_buyers_in_create_slot, {AGG} FROM l GROUP BY 1 ORDER BY 1").df().to_string(index=False))
P("\n7. SIZE x HOUR: graduation % by creation-slot SOL band (rows) and 6-hour launch window (columns), non-instant\n" + c.execute(f"SELECT {B.format(x='cs_buy')} band, round(avg(grad::INT) FILTER (WHERE hr < 6) * 100, 2) h00_05, round(avg(grad::INT) FILTER (WHERE hr BETWEEN 6 AND 11) * 100, 2) h06_11, round(avg(grad::INT) FILTER (WHERE hr BETWEEN 12 AND 17) * 100, 2) h12_17, round(avg(grad::INT) FILTER (WHERE hr >= 18) * 100, 2) h18_23 FROM l GROUP BY 1 ORDER BY 1").df().to_string(index=False))
P("\nNOTE: descriptive only.  The creation-slot buy is partly the launcher's own money and is part of curve progress (a bigger first buy is mechanically closer to graduation: ~85 SOL fills the curve); graduation can be bought (instant buyouts, shown apart).  Outsiders' returns use the group marks of lab_ (one mark per group, about 1.0-1.1x what can be paid out, new_ideas_results.txt 24.4).")
P.done()
