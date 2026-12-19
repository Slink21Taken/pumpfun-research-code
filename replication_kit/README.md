# Blind rebuild: instructions for whoever does it

You work in a new, empty directory, without seeing the original code. Your job is to **independently compute** the quantities in `CLAIM_SPECS.md` from the raw data in `data/`, and to report them in `results.json`.

You are a clean room. Someone else will compare your numbers with sealed expected values afterwards. You will never see those values, and that is the point.

## Hard rules
1. **Do not read anything outside this directory**, except by following the symlinks in `data/` to open the parquet files. In particular, do not open, list or search the original repository. Do not use any memory or notes from earlier sessions.
2. **Write all code yourself** from the definitions in `CLAIM_SPECS.md`. You may use any Python library available. Do not search the internet for this dataset or project.
3. **When a definition is ambiguous, pick one reading, write it down in `DECISIONS.md` before computing, and keep it.** Do not compute several readings and choose afterwards.
4. **Resources:** the machine has 15 GB RAM and is shared. Keep one heavy job at a time, run with `nice`, and keep memory ≤ 4 GB per process. Process data in chunks (per file or per day).
5. Report every failure, crash or rerun in `LOG.md`. Keep first outputs; don't overwrite them silently.
6. If a spec is impossible with the data in `data/`, report `null` for it with the reason. Do not guess.

## Data
- `data/<date_dir>/<table>/<file>.parquet`: `trade`, `create` and `graduate` for all date_dirs `2026-08_d01-12` … `2026-10_d01-12`; `txmeta` from 2026-09-01 on; `swap` for `2026-09_d01-12` only (52 GB, about 2.4 GB per file: read only the columns and days you need).
- The data are pump.fun events (Solana), 2026-08-08 → 2026-10-08. All timestamps are UTC (`block_time`).
- The column `signature` joins `create`, `trade`, `graduate` and `txmeta`; `(slot, tx_index)` also identifies a transaction. `first_signer`, `tip_provider`, `tip_amount`, `priority_fee` and `num_signers` are columns of `txmeta`.
- Files are roughly 12 h each. **Files can overlap in time and can contain duplicate rows**, so read the specs' dedup rules.
- Inspect the schemas yourself (`pyarrow.parquet.read_schema`).

## Deliverables (in this directory)
- `results.json`: `{"R01a": <number or null>, ...}`, one entry per spec id in `CLAIM_SPECS.md`, full precision.
- `DECISIONS.md`: every interpretation you had to make, written before the computation it affects.
- `LOG.md`: what you ran, in order, with run times, errors and reruns.
- `code/`: all scripts, runnable from scratch.

When done, say so and stop. Do not try to judge whether your numbers are "right".

## Order and time
Suggested order, cheapest first: T09, T08, T11, T01, T05, T13, T06, T10, T12, T07, T03, T02, T04. Each spec stands alone; if time runs out, report the finished ones and `null` for the rest.
