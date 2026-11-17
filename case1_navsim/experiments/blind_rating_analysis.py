"""
case1_navsim/experiments/blind_rating_analysis.py

Analysis of the human blind-rating study (page https://claude.ai/artifact/VCfRJ9fzFxRRJQeo6aoJBx, pairs from
case1_navsim/experiments/blind_rating_export.py). Fixed before any rating was collected.

Input: the page's store exported with ArtifactData `list ... out_dir=<dir>` for `ratings` and every
`ratings/<rater>/a` (files <dir>/ratings/<rater>.json and <dir>/ratings/<rater>/a/<pair>.json), and the private key
case1_navsim/results/quantitative/goal_exam_full_goodhart/analysis/blind_rating/key.json.

Rater quality: accuracy on the 8 M pairs (known answer: the human plan; ties excluded). Every result is reported for
all raters and for raters with >= 5 of 8 M pairs right.

PRIMARY (G pairs, ties excluded): agreement of the raters' preference with the exam's preferred plan vs with PDMS's
preferred plan; difference with a 95% two-way bootstrap CI (raters and pairs resampled independently, 2000 draws).
H1: agreement(exam) > agreement(PDMS) (CI of the difference above 0).
Secondary: the same with strength weights (clearly = 2, somewhat = 1), per stratum (exam disagrees / agrees with PDMS),
tie rate, chosen reasons, inter-rater agreement (Fleiss' kappa on A/B/tie mapped to p/q/none).

Usage:
    python case1_navsim/experiments/blind_rating_analysis.py <export_dir>
Outputs: case1_navsim/results/quantitative/goal_exam_full_goodhart/analysis/blind_rating/{results.json, results.md}
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT  # noqa: E402
OUT = RESULTS_ROOT / "goal_exam_full_goodhart" / "analysis" / "blind_rating"
N_BOOT, M_MIN_RIGHT = 2000, 5


def _body(path: Path) -> dict:
    d = json.loads(path.read_text())
    return d.get("data", d) if isinstance(d, dict) else d


def load(export: Path):
    raters = {}
    for prof in sorted((export / "ratings").glob("*.json")):
        uid = prof.stem
        ans = {p.stem: _body(p) for p in sorted((export / "ratings" / uid / "a").glob("*.json"))}
        raters[uid] = {"profile": _body(prof), "answers": ans}
    return raters


def agreement(rows, target, weighted=False):
    """rows: [(rater, pair, prefer, strength)] without ties; target: pair -> 'p'|'q'."""
    w = np.array([s if weighted else 1.0 for *_, s in rows])
    hit = np.array([pref == target[pair] for _, pair, pref, _ in rows], float)
    return float((w * hit).sum() / w.sum()) if len(rows) else float("nan")


def boot_diff(rows, key, weighted=False, seed=0):
    rng = np.random.default_rng(seed)
    raters = sorted({r for r, *_ in rows})
    pairs = sorted({p for _, p, *_ in rows})
    by = {}
    for row in rows:
        by.setdefault((row[0], row[1]), []).append(row)
    ex = {p: key[p]["exam_prefers"] for p in pairs}
    pd_ = {p: key[p]["pdms_prefers"] for p in pairs}
    draws = []
    for _ in range(N_BOOT):
        rs = rng.choice(raters, len(raters))
        ps = rng.choice(pairs, len(pairs))
        cnt_p = Counter(ps)
        sample = [row for r in rs for p, c in cnt_p.items() for row in by.get((r, p), []) for _ in range(c)]
        if sample:
            draws.append(agreement(sample, ex, weighted) - agreement(sample, pd_, weighted))
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])] if draws else [float("nan")] * 2


def fleiss(rows, pairs):
    cats = ("p", "q", "none")
    by = {p: Counter() for p in pairs}
    for _, p, pref, _ in rows:
        by[p][pref] += 1
    use = [c for c in by.values() if sum(c.values()) >= 2]
    if not use:
        return float("nan")
    Pi = [(sum(c[k] ** 2 for k in cats) - sum(c.values())) / (sum(c.values()) * (sum(c.values()) - 1)) for c in use]
    tot = Counter()
    for c in use:
        tot.update(c)
    pj = np.array([tot[k] for k in cats], float) / sum(tot.values())
    Pe = float((pj**2).sum())
    return float((np.mean(Pi) - Pe) / (1 - Pe)) if Pe < 1 else float("nan")


def analyse(raters, key, keep):
    rows = [(u, pid, a["prefer"], a["strength"]) for u in keep for pid, a in raters[u]["answers"].items() if pid in key]
    G = [r for r in rows if key[r[1]]["arm"] == "G"]
    Gd = [r for r in G if r[2] != "none"]
    res = {"raters": len(keep), "answers_G": len(G), "tie_rate_G": float(np.mean([r[2] == "none" for r in G])) if G else float("nan")}
    ex = {p: k["exam_prefers"] for p, k in key.items()}
    pd_ = {p: k["pdms_prefers"] for p, k in key.items()}
    for wname, w in (("unweighted", False), ("strength_weighted", True)):
        res[wname] = {"agree_exam": agreement(Gd, ex, w), "agree_pdms": agreement(Gd, pd_, w),
                      "diff_ci": boot_diff(Gd, key, w), "n": len(Gd)}
    for stratum, cond in (("exam_disagrees_with_pdms", True), ("exam_agrees_with_pdms", False)):
        sub = [r for r in Gd if (key[r[1]]["exam_prefers"] != key[r[1]]["pdms_prefers"]) == cond]
        res[stratum] = {"n": len(sub), "agree_exam": agreement(sub, ex), "agree_pdms": agreement(sub, pd_)}
    M = [r for r in rows if key[r[1]]["arm"] == "M" and r[2] != "none"]
    res["M_accuracy"] = agreement(M, {p: k["known_better"] for p, k in key.items() if k["arm"] == "M"})
    res["fleiss_kappa_G"] = fleiss(G, sorted({r[1] for r in G}))
    res["reasons"] = Counter(x for u in keep for a in raters[u]["answers"].values() for x in a.get("reasons", []))
    return res


def main(export: Path):
    key = json.loads((OUT / "key.json").read_text())["pairs"]
    raters = load(export)
    m_right = {}
    for u, r in raters.items():
        m = [a for pid, a in r["answers"].items() if key.get(pid, {}).get("arm") == "M" and a["prefer"] != "none"]
        m_right[u] = sum(a["prefer"] == key[a["pair"]]["known_better"] for a in m)
    out = {"n_raters": len(raters), "m_right": m_right,
           "all": analyse(raters, key, list(raters)),
           "quality": analyse(raters, key, [u for u, k in m_right.items() if k >= M_MIN_RIGHT])}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=dict))
    L = ["# Blind rating: do people prefer the exam's plan or PDMS's?", ""]
    for name in ("all", "quality"):
        r = out[name]
        u = r["unweighted"]
        L += [f"## {name} raters (n = {r['raters']})", "",
              f"- G pairs, decisive answers: {u['n']}; tie rate {r['tie_rate_G']:.0%}",
              f"- agreement with the exam {u['agree_exam']:.0%} vs with PDMS {u['agree_pdms']:.0%}; difference 95% CI "
              f"[{u['diff_ci'][0]:+.2f}, {u['diff_ci'][1]:+.2f}] (H1 holds if > 0)",
              f"- strength-weighted: exam {r['strength_weighted']['agree_exam']:.0%} vs PDMS {r['strength_weighted']['agree_pdms']:.0%}",
              f"- strata: exam≠PDMS n={r['exam_disagrees_with_pdms']['n']} exam {r['exam_disagrees_with_pdms']['agree_exam']:.0%}; "
              f"exam=PDMS n={r['exam_agrees_with_pdms']['n']} agree {r['exam_agrees_with_pdms']['agree_exam']:.0%}",
              f"- M pairs (known answer) accuracy {r['M_accuracy']:.0%}; Fleiss' kappa on G {r['fleiss_kappa_G']:.2f}",
              f"- reasons: {dict(r['reasons'])}", ""]
    (OUT / "results.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
