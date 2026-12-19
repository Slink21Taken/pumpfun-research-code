#!/usr/bin/env python3
"""
download_hf_tables.py -- fetch selected tables of selected date_dirs of Slinky21/Pumpfun_v2_dataset into the local cache layout
(hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/<rev>/p01_2026-08_to_2026-11/<date_dir>/<table>/<file>).

 * file list + exact byte sizes come from the public HF tree API (read-only);
 * a file is skipped if it already exists with the exact expected size; otherwise downloaded with curl (resume with -C -) to <file>.part, size-checked, then renamed;
 * after the run every expected file is re-verified by size and a summary is printed (any mismatch is listed and the exit code is 1).

Usage: python download_hf_tables.py --dirs 2026-08_d01-12 ... --tables create graduate trade [--workers 4] [--dry-run]
"""
import argparse, json, os, subprocess, sys, glob, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = "Slinky21/Pumpfun_v2_dataset"
BASE = "p01_2026-08_to_2026-11"
ROOT_GLOB = "hf_cache/datasets--Slinky21--Pumpfun_v2_dataset/snapshots/*/" + BASE


def tree(path):
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/main/{BASE}/{path}?recursive=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        return [x for x in json.load(r) if x.get("type") == "file"]


def fetch(item, root):
    rel = item["path"][len(BASE) + 1:]           # <date_dir>/<table>/<file>
    dest = os.path.join(root, rel)
    size = item["size"]
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return rel, size, "skip"
    part = dest + ".part"
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{item['path']}"
    for attempt in range(4):
        subprocess.run(["curl", "-sL", "--fail", "-C", "-", "--retry", "3", "-o", part, url], check=False)
        if os.path.exists(part) and os.path.getsize(part) == size:
            os.replace(part, dest)
            return rel, size, "ok"
        if os.path.exists(part) and os.path.getsize(part) > size:
            os.remove(part)
    return rel, size, "FAIL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--tables", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="keep only files whose name contains one of these substrings (e.g. swap_20260816T140236)")
    a = ap.parse_args()
    roots = glob.glob(ROOT_GLOB)
    if not roots:                                  # fresh clone: create the local layout
        roots = [ROOT_GLOB.replace("*", "main")]; os.makedirs(roots[0], exist_ok=True)
    root = roots[0]
    items = []
    for d in a.dirs:
        for t in a.tables:
            try:
                got = tree(f"{d}/{t}")
            except Exception as e:
                print(f"[warn] {d}/{t}: {e}", flush=True); continue
            items += got
    if a.only:
        items = [i for i in items if any(k in i["path"].split("/")[-1] for k in a.only)]
    tot = sum(i["size"] for i in items)
    todo = [i for i in items if not (os.path.exists(os.path.join(root, i["path"][len(BASE)+1:])) and os.path.getsize(os.path.join(root, i["path"][len(BASE)+1:])) == i["size"])]
    print(f"{len(items)} files, {tot/1e9:.2f} GB expected; {len(todo)} to download ({sum(i['size'] for i in todo)/1e9:.2f} GB)", flush=True)
    st = os.statvfs(root); free = st.f_bavail * st.f_frsize
    print(f"free disk: {free/1e9:.1f} GB", flush=True)
    if a.dry_run:
        return
    if sum(i['size'] for i in todo) > free * 0.6:
        sys.exit("refusing: download would use more than 60% of free disk")
    done = 0; fail = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch, i, root) for i in items]
        for f in as_completed(futs):
            rel, size, status = f.result()
            done += 1
            if status == "FAIL":
                fail.append(rel)
            if status != "skip" or done % 50 == 0:
                print(f"[{done}/{len(items)}] {status} {rel} {size/1e6:.0f} MB", flush=True)
    bad = [i["path"] for i in items if not (os.path.exists(os.path.join(root, i["path"][len(BASE)+1:])) and os.path.getsize(os.path.join(root, i["path"][len(BASE)+1:])) == i["size"])]
    print(f"VERIFY: {len(items)-len(bad)}/{len(items)} files present with exact size; mismatches: {len(bad)}", flush=True)
    for b in bad[:20]:
        print("  MISSING/BAD:", b)
    print("FINISHED", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
