# Rules fixed before the confirmation runs

Exact copies of the rule files. Nothing was edited, so their SHA-256 values can be compared with `prereg_log.txt`, which records the time and the hash of each file. Some entries list only the first 16 characters.

| File | SHA-256 starts with | Log entry (UTC) |
|---|---|---|
| `rules_2026-12-12_main.txt` | `7c60044910ab0a48` | 2026-12-12 13:37:47 |
| `rules_2026-12-12_apps_crowding_learning.txt` | `9e83c175dd6f54b9` | 2026-12-12 16:21:23 |
| `rules_2026-12-13_leaderboard_disposition.txt` | `8be4a0a3552aba74` | 2026-12-13 13:03:03 |
| `rules_2026-12-13_unsupervised_scan.txt` | `29a28e9f166cfff1` | 2026-12-13 14:55:23 |

Check: `sha256sum preregistration/rules_*`

**What this shows, and what it does not.** The log was kept by the author, not by an outside registry, and the files were published later. It documents the order of work; it is not independent proof of it. The data already existed when the rules were written: discovery used launches up to September 12, 2026, confirmation used September 13 to October 8.

File names in the log refer to the private working folder. Not every file it mentions is in this repository.
