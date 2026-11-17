"""
independent_examiner/stage4_evidence/add_progress_gate.py

IE v2 for a store whose v1 evidence already exists, e.g. the side experiments (Goodhart best-of-k, mutation test).
IE v2 = the v1 safety exam + the progress gate. The safety metrics, their code and the bank are byte-identical to v1,
so the v2 evidence is the v1 evidence plus the two gate columns that compute_goal_evidence.py writes under IE_CONFIG=v2:

    gate__human_length_m    executed path length of the store's `human` source
    gate__progress_ratio    executed path length of the source / gate__human_length_m

Writes <store>_v2/{scene_tags.json, evidence/<source>.csv}, with inputs/ symlinked to the v1 store.

Usage:
    IE_CONFIG=v2 PYTHONPATH=. python independent_examiner/stage4_evidence/add_progress_gate.py <v1 store dir>
"""

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from independent_examiner.stage4_evidence.compute_goal_evidence import path_length  # noqa: E402
from independent_examiner.stage4_evidence.evidence_store import load_progress_gate  # noqa: E402


def main(v1: Path) -> None:
    gate = load_progress_gate()
    v2 = v1.parent / (v1.name + "_v2")
    (v2 / "evidence").mkdir(parents=True, exist_ok=True)
    (v2 / "inputs").mkdir(exist_ok=True)
    for d in (v1 / "inputs").iterdir():
        link = v2 / "inputs" / d.name
        if not link.exists():
            link.symlink_to(Path("..") / ".." / v1.name / "inputs" / d.name)
    shutil.copy(v1 / "scene_tags.json", v2 / "scene_tags.json")
    trajs = v1 / "inputs" / "trajectories"
    with np.load(trajs / "human.npz") as z:
        tokens = [str(t) for t in z["tokens"]]
        human_len = np.array([path_length(s) for s in z["sim_states"]])
    for ev in sorted((v1 / "evidence").glob("*.csv")):
        with np.load(trajs / f"{ev.stem}.npz") as z:
            assert [str(t) for t in z["tokens"]] == tokens, ev.stem
            ratio = {t: path_length(s) / h if h > 1e-6 else float("nan") for t, s, h in zip(tokens, z["sim_states"], human_len)}
        hl = dict(zip(tokens, human_len))
        with open(ev) as f, open(v2 / "evidence" / ev.name, "w", newline="") as g:
            r, w = csv.reader(f), csv.writer(g)
            w.writerow(next(r) + ["gate__human_length_m", "gate__progress_ratio"])
            for row in r:
                w.writerow(row + [repr(float(hl[row[0]])), repr(float(ratio[row[0]]))])
        print(f"[gate] {ev.stem}: pass rate {np.mean([(hl[t] < gate['min_reference_length_m']) or (ratio[t] >= gate['min_ratio']) for t in tokens]):.3f}")
    print(f"[gate] wrote {v2}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
