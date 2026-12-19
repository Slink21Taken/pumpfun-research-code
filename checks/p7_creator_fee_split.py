"""P7 re-split: creator fees are income of the launcher's side.  Source: out/newideas/s_p7_{disc,conf}.csv (no rerun of the study).
pool_fees are an estimate (1.02% of pool buys and sells) that also contains an unknown creator part; s = share of pool fees that goes to the creator."""
import pandas as pd
z = pd.concat([pd.read_csv(f"./out/newideas/s_p7_{m}.csv") for m in ("disc", "conf")])
z = z[~z.inst.astype(bool)].set_index("block"); z["fees_total"] = z.platform_fee + z.creator_fee + z.pool_fees; L = -z.outsiders
t = pd.DataFrame({"launches": z.launches, "loss_SOL": L.round(0), "fees_as_logged": z.fees_total / L, "launcher_trading": z.linked / L, "create_slot": z.create_slot / L, "curve_creator_fee": z.creator_fee / L, "pool_fees_est": z.pool_fees / L})
for s in (0, .3, .5):
    cr = z.creator_fee + s * z.pool_fees
    t[f"venue_s{s}"] = (z.fees_total - cr) / L; t[f"launcher_s{s}"] = (z.linked + cr) / L
t["rest(left-boost+unexpl)"] = 1 - t.fees_as_logged - t.launcher_trading - t.create_slot
print(t.round(3).to_string())
c = t.loc[["B08", "B09", "B10", "B11", "B12"]]
for s in (0, .3, .5): print(f"creator share of pool fees {s}: venue fees > launcher side in {(c[f'venue_s{s}'] > c[f'launcher_s{s}']).sum()} of 5 confirmation blocks; venue {c[f'venue_s{s}'].min():.1%}-{c[f'venue_s{s}'].max():.1%}, launcher {c[f'launcher_s{s}'].min():.1%}-{c[f'launcher_s{s}'].max():.1%}")
