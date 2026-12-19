# pump.fun launches, trades and pools: analysis code

Code for a study of token launches on pump.fun and their PumpSwap pools on Solana, 2026-08-08 to 2026-10-08.

**Data:** https://huggingface.co/datasets/Slinky21/Pumpfun_v2_dataset

| Table | Events in the study period |
|---|---|
| `create` | 2,209,546 token creations |
| `trade` | 214,500,896 trades on the bonding curve (218,312,183 rows with duplicates) |
| `graduate` | 66,859 graduations |
| `swap` | 1,928,151,965 raw rows over all exchanges; 586,621,351 in pools of graduated tokens |
| `txmeta`, `program`, `other` | Transaction details, other launchpads' events, token transfers (parts of the period) |

## Setup
Run everything **from the repository root**. The scripts use relative paths.

```bash
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/pip install --no-deps lifelines==0.30.3
mkdir -p out/coverage out/suite/blocks out/validation out/improvements out/newideas/base out/newideas4 out/swap_run out/swap_extract duckdb_tmp
cp data/gap_mask_bins.parquet out/coverage/d1_mask_bins.parquet
cp data/app_fees.json out/newideas4/app_fees.json
cp data/windows.json out/validation/windows.json

# see sizes first, then download
venv/bin/python download_hf_tables.py --dirs 2026-09_d13-24 --tables create graduate trade --dry-run

# after every download: list the files and their time ranges
venv/bin/python coverage_diag/make_manifest.py
```

`create`, `graduate` and `trade` are the small tables. All `swap` files together are about 277 GB. The scripts were written for a machine with 15 GB of memory and run one at a time.

## What is where

| Folder | Content |
|---|---|
| `todo_diag/universe.py` | **Start here.** The shared rules for reading the tables |
| `swap_run/` | Compact extract of the raw swaps (`x1_extract.py` and following), checks of the extract, pool studies |
| `newideas/` | Main studies. `b*` build tables, `s_*` and `s4_*` are the studies, `lb_*` the profit list, `p5_*` the disposition effect, `t*` tests, `v*` independent checks, `h*` post hoc, `x_*` exploration |
| `coverage_diag/` | How complete the data is, compared with the chain |
| `validation_diag/`, `claims_suite/` | Earlier claims, rerun on twelve 5-day blocks |
| `mv/` | Each claim under many analysis choices |
| `step3/` | Second implementation, checks on chain, multiple testing |
| `recheck/` | Results redone with the real launcher and without the buy-and-burn vault |
| `improvements_diag/`, `todo_diag/` | Tests of single weak points |
| `idea30_*`, `idea31v_*`, `idea_pred_*` | Launch number, custom creator fee, graduation prediction |
| `pattern_scan/` | Unsupervised scan (needs its own environment) |
| `checks/` | Dataset totals, comparison with an independent dataset |
| `preregistration/` | Rules fixed before the confirmation runs |
| `replication_kit/` | Definitions for a blind rebuild, without expected values |

### Order for the main studies
1. `swap_run/x1_extract.py`, then `x3` to `x7` (needs all raw swap files)
2. `newideas/b0_base.py` to `b11_launcher.py`
3. `newideas/run_disc.sh` (discovery), then `newideas/run_conf.sh` (confirmation)
4. `newideas/run_conf4.sh` (apps, crowding, learning)

The claims suite reads `out/validation/windows.json`, the three reference windows (chosen by hand from the output of `validation_diag/val00_coverage.py`). The `queue_*.sh` files in `claims_suite/` show the order.

The single files in the root folder besides `idea30_*`, `idea31v_*` and `idea_pred_*` are older helpers that other scripts import.

Blocks B01 to B12 are five days each. B01–B05 and B07 are discovery, B08–B12 confirmation. B06 is not used because of a gap in the data.

## Before you use the data
- **Duplicates:** files overlap. Keep one row per `payload_hash`, and one creation per `mint`.
- **Gaps:** about 2% of events are missing in short dropouts. `data/gap_mask_bins.parquet` lists the affected bins of 150 slots.
- **`creator` is not always the launcher.** From 2026-09-12 use the signer of the creation transaction (`newideas/b11_launcher.py`).
- **Amounts:** `sol_amount` excludes fees. Buyers pay fees on top.
- **`is_buy` is true or empty.** Empty means a sell.
- **Other currencies:** launches not priced in SOL show reserves of zero.
- **`other`** holds only about 1% of token transfers. Not finding a transfer there means nothing.

## Limits
- This is research code, kept close to the form in which it produced the results. Comments sometimes refer to internal notes that are not included.
- Left out on purpose: the model that matches one operator's wallets over time, the scripts that trace funding between wallets, and lists of wallets. The main studies do assign wallets to a launch's operator when they act together at that launch. A few platform and service addresses are written into the code.
- Some older scripts read results of earlier steps that are not included. They are here to show the method and do not all run from a fresh clone.
- Results are associations between wallets, not statements about people. Nothing here is financial advice.

Written with the help of an AI coding assistant (Claude).
