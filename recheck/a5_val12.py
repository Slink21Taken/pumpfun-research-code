#!/usr/bin/env python3
"""a5_val12.py <B08..B12> -- claims_suite/val12_blocks.py (#24, #25, #27) with the data root redirected to out/recheck/root (creator := signer) and its outputs to out/suite_launcher/; code unchanged."""
import sys, os; P0 = "."; [sys.path.insert(0, f"{P0}/{x}") for x in ("", "improvements_diag", "validation_diag")]
import val_common as V; V.ROOT = f"{P0}/out/recheck/root/{os.path.relpath(V.ROOT, P0)}"; s = open(f"{P0}/claims_suite/val12_blocks.py").read(); n = s.count("out/suite/blocks_val12") + s.count("out/suite/val12_stage"); assert n >= 2
s = s.replace("out/suite/blocks_val12", "out/suite_launcher/blocks_val12").replace("out/suite/val12_stage", "out/suite_launcher/val12_stage"); exec(compile(s, "val12_blocks", "exec"), {"__name__": "__main__"})
