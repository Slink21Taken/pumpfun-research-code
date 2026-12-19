# CLAIM_SPECS: the thirteen results that need an independent rebuild most (definitions only; no expected values)

All times are UTC. "Slot + k" means k Solana slots later. Unless a spec says otherwise, use these common definitions.

## Common definitions
- **Launch:** one record per `mint` in `create`, from the row with the earliest `block_time` (ties: smallest `payload_hash`). ct = that time, cslot = its `slot`, csig = its `signature`. A mint is **mayhem** if any of its create rows has `is_mayhem_mode = true`.
- **Launcher:** `first_signer` of the `txmeta` row whose `signature` = csig. Where no such row exists (before 2026-09-01, gaps), use the create row's `creator`.
- **Trade row:** a `trade` row with `virtual_sol_reserves` > 0 and `virtual_token_reserves` > 0, one per `payload_hash`. Buy = `ix_name` starts with `buy`; sell = `ix_name = 'sell'`; ignore other rows. Order inside a mint: `slot`, `tx_index` (NULL = 0), `payload_hash`.
- **vs, vt:** `virtual_sol_reserves`, `virtual_token_reserves` of a row (state after the trade). **Price** = vs / vt.
- **Money (SOL = lamports / 1e9):** a buy costs `sol_amount + fee + creator_fee`; a sell brings `sol_amount - fee - creator_fee` (NULL fees = 0).
- **24-hour horizon:** only trades with `block_time` ≤ ct + 24 h count.
- **Graduated within 24 h:** the mint's earliest `graduate` row is ≤ ct + 24 h.
- **Curve value of T unsold tokens** at 24 h, with vs, vt of the mint's last trade row inside the horizon: 0.9875 × min(vs − vs·vt / (vt + T), max(vs − 30e9, 0)) lamports.
- **Sides of a launch:** L = launcher, the row's `creator`, and every wallet with a buy whose `signature` = csig. S = other wallets with a buy in slot cslot. O = all other traders. The wallet `BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s` (platform agent) belongs to no side.
- **Blocks:** B10 = 2026-09-23 00:00 → 09-28 00:00, B11 = 2026-09-28 00:00 → 10-03 00:00 (start inclusive, end exclusive), by ct.
- **Curve set C(X):** launches with ct in block X that are not mayhem, have ≥ 1 trade row inside the horizon, and did **not** graduate within 24 h.
- **Pool window W7:** 2026-09-08 00:00 ≤ t < 2026-09-11 15:00 (the only days with raw `swap` files).
- **Pool swap:** a `swap` row with `dex = 'pumpswap'`, one leg the mint and the other leg wrapped SOL (`So11111111111111111111111111111111111111112`), one per `payload_hash`. Buy = the mint is the output. Pool buys cost 1.0102 × the SOL leg; pool sells bring the SOL leg.
- **Boost vault:** in a pool, a wallet that trades in no other pool, never sells, makes its first buy within 60 slots after graduation, and buys 17.575 to 17.590 SOL in total. Leave it out of every side and every count of traders.

## T01: Do launchers repeat extraction? (P11)
- **Extraction** for every non-mayhem launch since 2026-08-09 00:00 with ≥ 1 trade row that did not graduate within 24 h: per side, PnL = cash received − cash paid + curve value of max(tokens bought − tokens sold, 0) of the whole side. Extraction = L's PnL > 0.5 SOL and O's PnL < −0.5 SOL.
- **History** of a launch: the same launcher's launches from that set with ct + 24 h ≤ this launch's ct. n = their number, share = extractions / n.
- Among launches of C(B11) with n ≥ 3: **T01a** = extraction rate where share > 0.5. **T01b** = extraction rate where share ≤ 0.1. **T01c** = extraction rate of all of C(B11).

## T02: Where do outsiders' losses go? (P7)
- **Set:** non-mayhem launches with ct in W7, ≥ 1 trade row, and no graduation within 1 second of ct. Curve trades and pool swaps inside the horizon.
- Side PnL = cash received − cash paid + value of the side's unsold tokens. Not graduated within 24 h: curve value. Graduated: with p = price (lamports per raw token) of the last pool swap ≥ 0.001 SOL inside the horizon and k = 84.99e9 × 206.9e12: S = √(k·p), K = √(k/p), value = 0.9875 × min(S·T / (K + T), max(S − 17.5845e9, 0)) lamports.
- **T02a** = total PnL of O (SOL). **T02b** = −(total PnL of L) / (total PnL of O). **T02c** = −(total PnL of S) / (total PnL of O). **T02d** = total fees / |total PnL of O|, fees = all curve `fee + creator_fee` + 0.0102 × (SOL legs of all pool buys and sells, vault excluded).

## T03: Who earns by time of entry? (P14)
- Same set, trades and token values as T02, but **per (launch, wallet)**. Leave out positions that sold more than 1.001 × the tokens they bought, and positions without a buy.
- Groups: L; S; **pool-only** = O wallets without any curve buy. Pooled return = total PnL / total cost.
- **T03a** = L. **T03b** = S. **T03c** = pool-only.

## T04: How many large pools are filled by wallet swarms? (#6)
- **Set:** non-mayhem mints whose earliest `graduate` row lies in W7 and whose pool has ≥ 300 distinct traders in the 24 h after graduation.
- Link two pools if the Jaccard index of their trader sets is ≥ 0.5 (exact, or MinHash with ≥ 128 hashes). A group = a connected component of ≥ 5 pools.
- **T04a** = number of pools in the set. **T04b** = share of them in groups. **T04c** = median, over grouped pools, of the share of the pool's traders that belong to ≥ half of the group's pools.

## T05: Does wallet performance persist, and can it be copied? (P2)
- **Position:** (launch in C(X), wallet not in L, not the agent) with a buy; cost ≥ 0.01 SOL; sold ≤ 1.001 × bought. Return = (received + curve value of its own unsold tokens) / cost − 1, limited to [−1, 10].
- **Abnormal return** = return − mean return of all positions of the same block, same UTC day of the first buy, same entry-age band (first-buy slot − cslot: 0; 1–2; 3–25; 26–200; 201–2,000; more) and same stake class (cost > 0.5 SOL or not).
- **T05a** = Spearman correlation, across wallets with ≥ 20 positions in both B10 and B11, of the mean abnormal return in B10 and in B11.
- **Copying:** leaders = the 300 wallets with the highest t (mean / (sd / √n) of the abnormal return in B10) among those with ≥ 30 positions and a positive total profit in B10. For each leader position in B11 with a first sale in a later slot than its first buy: buy price = last price of the mint at or before slot (first buy + 1), sell price = last price at or before slot (first sale + 1). Copy return = sell / buy × 0.9875 / 1.0125 − 1, limited to ≤ 10. **T05b** = mean over all copies.

## T06: Holding time or timing? (P1 "own clock")
- Positions as in T05 for B11, with 95% to 100.1% of the tokens sold, and only wallets with ≥ 20 such positions. le = ln(cost / tokens bought / 1.0125), lx = ln(received / tokens sold / 0.9875). Drop |lx − le| ≥ 5.
- For each wallet put its positions in a random order and give each the holding time (first sale − first buy) of the next one (the last gets the first's). lp = ln price of the last trade strictly before (first buy + borrowed time). lb = ln price of the last trade strictly before the first sale. Leave out positions where either price does not exist.
- **T06a** = cov(lp − le, lx − le) / var(lx − le). **T06b** = cov(lb − lp, lx − le) / var(lx − le). **T06c** = share of wallets whose mean of lb − lp divided by its standard error exceeds 2.

## T07: Do the August winners keep winning? (P1 persistent wallets)
- Windows: AUG = 2026-08-16 00:00 → 08-20 22:00, NEW1 = 2026-09-21 00:00 → 09-25 22:00. All mints, trade rows as defined.
- For every buy or sell in a window: entry = √(price of the mint's previous row × the row's own price); forward = price of the mint's first row with `block_time` ≥ the trade's + 300 s, taken from the window only. r = forward / entry − 1. excess = r − median r of the mint's scored trades in the window. A buy wins if excess > 0, a sell if excess < 0; excess = 0 is dropped.
- **List:** the 500 wallets with the highest win rate in AUG among wallets with ≥ 100 scored trades (agent left out; ties by address).
- **T07a** = win rate of the list's scored trades in NEW1 − win rate of all other wallets' (agent left out), both pooled over trades. **T07b** = the same difference without trades the list or others made within 10 seconds after ct or in tokens they launched (mints without a create row stay in).

## T08: How predictable is graduation after 60 seconds? (prediction model)
- **Set:** non-mayhem launches with ct in B11, ≥ 1 trade row in [ct, ct + 60 s], not graduated by ct + 60 s. Outcome = graduated by ct + 6 h.
- **T08a** = AUC of vs of the last trade row at or before ct + 60 s, used as the only score. **T08b** = AUC of a plain logistic regression fitted on the same set of B10 and applied to B11, with features ln(1 + buys), ln(1 + distinct buyers), ln(1 + SOL bought), ln(1 + sells), vs / 1e9, all up to ct + 60 s, standardised on B10. **T08c** = outcome rate.

## T09: Does success fall with a launcher's number of launches? (#30)
- Launches with ct in B11, not mayhem, ct ≤ block end − 6 h. k = running number of the launcher's launches (mayhem included) inside B11, ordered by ct, then mint. Success = graduated by ct + 6 h.
- Success rates: **T09a** k = 1–5. **T09b** k = 6–20. **T09c** k = 21–100. **T09d** k > 100.

## T10: Does a landing service pay? (P15)
- Positions as in T05 for B11. Service = `tip_provider` of the `txmeta` row of the position's **first buy** (join on `slot` and `tx_index`); 0 = none, 2 = Jito, 8 = Helius. Net return = (received + value of unsold tokens − cost − transaction costs) / cost, limited to [−1, 3]; transaction costs = for every curve trade of the position `priority_fee` + `tip_amount` + 5,000 × `num_signers` lamports.
- For service s keep wallets with ≥ 20 positions with s and ≥ 20 with 0. Cells = wallet × entry-age band (as T05) × size class of the first buy's `sol_amount` (< 0.1, < 0.5, < 2, more SOL). Difference = Σ d·w / Σ w over cells that have both, d = mean with − mean without, w = n₁n₀ / (n₁ + n₀).
- **T10a** = Jito. **T10b** = Helius.

## T11: Do crowded minutes cost a launch its buyers? (P12)
- **Set:** non-mayhem launches with ct in B11, ≥ 1 trade row inside the horizon, and no graduation within 1 second of ct.
- m = UTC minute of ct. n = number of non-mayhem launches (traded or not) in minute m by **other** launchers. n20 = the same count for minute m + 20 (it may lie after the block). y = ln(1 + number of distinct O wallets with a buy at `block_time` ≤ ct + 10 min).
- **T11a** = slope of y on ln(1 + n) in a least-squares regression with one effect per UTC clock hour. **T11b** = slope on ln(1 + n20) when ln(1 + n) and ln(1 + n20) are both in that regression. **T11c** = slope on ln(1 + n) alone with hour effects and launcher effects, only launchers with ≥ 5 launches in the set.

## T12: Do new wallets learn? (P6)
- **New wallet:** its first trade row in the whole data (`trade` files from 2026-08-08 on) is at or after 2026-09-23 00:00. **k** = running number of the wallet's first buys (one per mint, all mints, ordered by time, then mint) over all trade rows up to the end of the data.
- **Positions:** as in T05, for launches with 2026-09-23 00:00 ≤ ct < 2026-10-07 00:00 that are not mayhem and did not graduate within 24 h, by all wallets. Abnormal return as in T05 with cells = UTC day of the first buy × entry-age band × stake class (no block). Then keep positions of new wallets with k ≤ 100.
- **T12a** = slope of the abnormal return on log10(k) with one effect per wallet, only wallets whose k reaches at least 105. **T12b** = mean abnormal return at k = 51–100 minus mean at k = 1–5, pooled over positions of all new wallets. **T12c** = T12b using only positions with ≥ 1 sell inside the horizon (average the cells again without the others). **T12d** = T12b using only wallets whose k reaches at least 100.

## T13: Does the trading app matter? (#2)
- Positions as in T05 for B11. **App** = the part before the first `:` of `first_parent_program_discriminant` in the `txmeta` row of the position's **first buy** (join on `slot` and `tx_index`). Axiom = `FLASHX8DrLbgeR8FcfNV1F5krxYcYMUdBkrP1EPBtxB9`; DFlow = `DF1ow4tspfHX9JwWJsAb9epbkA8hmpSEAtxXy1V27QBH`; direct = `6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P` or empty / NULL.
- Difference of two apps over cells: Σ d·w / Σ w over cells that contain both, d = mean of the first app − mean of Axiom, w = n₁n₀ / (n₁ + n₀).
- **T13a** = direct − Axiom, cells = (mint, slot of the first buy), value = 100 × ln((`sol_amount` + `fee` + `creator_fee`) / `token_amount`) of the first buy. **T13b** = DFlow − Axiom, cells = (UTC day of the first buy, entry-age band, size class as in T10), value = 100 × return as in T05 limited to [−1, 3]. **T13c** = the same value, cells = (wallet, entry-age band, size class). **T13d** = T13b using only positions with ≥ 1 sell inside the horizon.

**Output:** `results.json` with the 40 keys T01a–c, T02a–d, T03a–c, T04a–c, T05a–b, T06a–c, T07a–b, T08a–c, T09a–d, T10a–b, T11a–c, T12a–d, T13a–d.
