# idea30_summary.py -- what the primary null rules out: 95% CI of the launch-20 -> launch-200 change (coef*ln 10) relative to the stratum mean outcome, plus minimum detectable effect (2.8*SE).
import numpy as np, pandas as pd
F = pd.read_csv("out/idea30/fit_primary.csv")
ln10 = np.log(10)
F["ci20_200_lo"] = F.ci_lo * ln10; F["ci20_200_hi"] = F.ci_hi * ln10
F["rel_lo_pct"] = 100 * F.ci20_200_lo / F.mean_y; F["rel_hi_pct"] = 100 * F.ci20_200_hi / F.mean_y
F["mde_20_200"] = 2.8 * F.se * ln10; F["mde_rel_pct"] = 100 * F.mde_20_200 / F.mean_y
cols = ["outcome", "stratum", "mean_y", "effect_20_to_200", "ci20_200_lo", "ci20_200_hi", "rel_lo_pct", "rel_hi_pct", "mde_20_200", "mde_rel_pct", "q_BH6"]
txt = F[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}")
print("WHAT THE PRIMARY NULL RULES OUT (change from launch 20 to launch 200 = coef*ln(10); 95% CI; relative to stratum mean outcome; MDE = 2.8*SE at 80% power, 5% two-sided)")
print(txt)
open("out/idea30/primary_ci_and_mde.txt", "w").write(txt + "\n")
