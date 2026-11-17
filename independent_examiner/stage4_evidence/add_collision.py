"""
independent_examiner/stage4_evidence/add_collision.py

IE v7, stage 4: the mandatory collision gate. For every trajectory source of a store, computes IE's own
at_fault_collision (metrics/safety/collision.py) on the pdm_simulated states and writes it next to the evidence, in
<store>/collision/<source>.csv. The evidence CSVs and frozen exams of the store are not touched: the gate is applied
on top of an exam score (S_v7 = (1 - at_fault_collision) * S_v6), it is never an exam metric.

Columns: scene_token, at_fault_collision (0/1), n_contacts, n_at_fault, first_at_fault_t (sample, -1 = none),
first_at_fault_type, not_at_fault_reasons ("ego stopped" / "hit from behind", ;-joined).

Usage:
    PYTHONPATH=. python independent_examiner/stage4_evidence/add_collision.py goal_exam_full_v3 [--workers 8]
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.scene_context import load_scene_context  # noqa: E402
from independent_examiner.stage4_evidence.metrics.safety.collision import collision_events, collision_inputs  # noqa: E402

_STATES: dict = {}
_CTX_DIR: Path = Path()


def _init(states, ctx_dir):
    global _STATES, _CTX_DIR
    _STATES, _CTX_DIR = states, ctx_dir


def _scene(arg):
    i, tok = arg
    ctx = load_scene_context(_CTX_DIR / f"{tok}.npz")
    out = {}
    for src, st in _STATES.items():
        ev = collision_events(collision_inputs(st[i], ctx))
        fault = [e for e in ev if e["at_fault"]]
        out[src] = (tok, float(bool(fault)), len(ev), len(fault), fault[0]["t"] if fault else -1,
                    fault[0]["type"] if fault else "", ";".join(sorted({e["reason"] for e in ev if not e["at_fault"]})))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    store = RESULTS_ROOT / args.store
    tr_dir = store / "inputs" / "trajectories"
    states, tokens = {}, None
    for f in sorted(tr_dir.glob("*.npz")):
        with np.load(f) as d:
            if tokens is None:
                tokens = d["tokens"]
            assert (d["tokens"] == tokens).all(), f
            states[f.stem] = d["sim_states"]
    rows = {s: [] for s in states}
    with Pool(args.workers, initializer=_init, initargs=(states, store / "inputs" / "scene_context")) as pool:
        for k, res in enumerate(pool.imap(_scene, list(enumerate(tokens)), chunksize=64)):
            for s, r in res.items():
                rows[s].append(r)
            if k % 2000 == 0:
                print(f"  {k}/{len(tokens)}", flush=True)
    out = store / "collision"
    out.mkdir(exist_ok=True)
    cols = ["scene_token", "at_fault_collision", "n_contacts", "n_at_fault", "first_at_fault_t", "first_at_fault_type", "not_at_fault_reasons"]
    for s, r in rows.items():
        df = pd.DataFrame(r, columns=cols)
        df.to_csv(out / f"{s}.csv", index=False)
        print(f"{s:20s} at-fault collision rate {df.at_fault_collision.mean():.4f}  (contacts in {(df.n_contacts > 0).mean():.4f})")


if __name__ == "__main__":
    main()
