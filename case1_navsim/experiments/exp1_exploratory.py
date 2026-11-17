"""
case1_navsim/experiments/exp1_exploratory.py

EXPLORATORY analyses of experiment 1 (not pre-registered; written after seeing session-1 answers, 2026-11-02).
Nothing here replaces or changes exp1_external_validity_analysis.py. Report results as exploratory.

  A. Perceptibility: does an evaluator's |score gap| predict whether the rater sees a difference at all (AUC)?
  B. Three-way agreement: rater {A, B, equal} vs evaluator {A, B, tie}, where the evaluator ties when its gap is
     below its q-quantile over all study pairs (q swept). Unlike pair accuracy this also uses the "equal" answers.
  C. Take-over: which plans the rater would take over, and how each evaluator scored them.
  D. Pairs where the rater and PDMS disagree in direction.

Usage:
    PYTHONPATH=. python case1_navsim/experiments/exp1_exploratory.py <export_dir> [--out <name>]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT  # noqa: E402

OUT = RESULTS_ROOT / "exp1_external_validity"
EVALUATORS = ("pdms", "pdms_terms", "ade", "fixed_classic", "fixed_allbank", "ie", "ie_v2")
QS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
N_BOOT, SEED = 2000, 0


def load_answers(src):
    out = []
    for f in sorted(Path(src).glob("ratings/*/a/*.json")):
        d = json.load(open(f))
        out.append(d.get("data", d))
    return out


def gap(key, item, ev):
    sid, ab = item.split("_")
    s = key["scenes"][sid]["scores"][ev]["safety"]
    return s[ab[0]] - s[ab[1]]


def boot_ci(items, stat):
    rng = np.random.default_rng(SEED)
    by = defaultdict(list)
    for it in items:
        by[it["scene"]].append(it)
    sids = list(by)
    vals = [stat([it for k in rng.choice(len(sids), len(sids)) for it in by[sids[k]]]) for _ in range(N_BOOT)]
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--out", default="exploratory_single")
    ap.add_argument("--sessions", type=int, nargs="*", help="keep only these 0-based sessions (default: all)")
    args = ap.parse_args()
    key = json.load(open(OUT / "key.json"))
    ans = [a for a in load_answers(args.export) if a["scene"] in key["scenes"]
           and (args.sessions is None or a["session"] in args.sessions)]
    for a in ans:
        a["rater"] = a["safety_pick"] if a["safety_pick"] in ("x", "y", "z") else ("equal" if a["safety"] == "equal" else "cant")
    rated = [a for a in ans if a["rater"] != "cant"]
    study_pairs = [f"{sid}_{ab}" for sid, s in key["scenes"].items() for ab in s["pair_cells"]]
    res, L = {"n_answers": len(ans), "n_used": len(rated)}, []
    L += ["# Experiment 1 - exploratory analyses (NOT pre-registered)", "",
          f"Sessions: {args.sessions if args.sessions is not None else 'all'}. Answers: {len(ans)} study pairs, {len(rated)} with A/B/equal. Written after seeing session-1 answers.", ""]

    # A. perceptibility
    L += ["## A. Does the evaluator's score gap predict that the rater sees a difference?", "",
          "AUC of |gap| for rater decisive (A/B) vs equal; 0.5 = gap says nothing about what a person can see.", "",
          "| Evaluator | AUC | n |", "|---|---|---|"]
    res["perceptibility_auc"] = {}
    for ev in EVALUATORS:
        xs = [(abs(gap(key, a["item"], ev)), a["rater"] != "equal") for a in rated]
        xs = [(g, y) for g, y in xs if np.isfinite(g)]
        y = [y for _, y in xs]
        auc = float(roc_auc_score(y, [g for g, _ in xs])) if len(set(y)) == 2 else float("nan")
        res["perceptibility_auc"][ev] = auc
        L.append(f"| {ev} | {auc:.2f} | {len(xs)} |")

    # B. three-way agreement with a tie margin
    L += ["", "## B. Three-way agreement (rater A/B/equal vs evaluator A/B/tie)", "",
          "Tie margin = q-quantile of the evaluator's |gap| over all 450 study pairs. Abstain (NaN) counts as tie.",
          "Cells: three-way agreement [95% CI]; in brackets after it, direction accuracy on rater-decisive pairs where the evaluator is decisive.", "",
          "| Evaluator | " + " | ".join(f"q={q:.1f}" for q in QS) + " |", "|---|" + "---|" * len(QS)]
    res["three_way"] = {}
    for ev in EVALUATORS:
        allg = np.array([abs(gap(key, it, ev)) for it in study_pairs])
        allg = allg[np.isfinite(allg)]
        cells, res["three_way"][ev] = [], {}
        for q in QS:
            m = float(np.quantile(allg, q)) if q > 0 else 0.0

            def call(a, m=m):
                g = gap(key, a["item"], ev)
                if not np.isfinite(g) or abs(g) <= m:
                    return "equal"
                ab = a["item"].split("_")[1]
                return ab[0] if g > 0 else ab[1]

            def agree(its):
                return float(np.mean([call(a) == a["rater"] for a in its])) if its else np.nan

            dirs = [call(a) == a["rater"] for a in rated if a["rater"] != "equal" and call(a) != "equal"]
            acc_dir = float(np.mean(dirs)) if dirs else float("nan")
            v, ci = agree(rated), boot_ci(rated, agree)
            res["three_way"][ev][str(q)] = {"margin": m, "agree": v, "ci95": ci, "dir_acc": acc_dir, "n_dir": len(dirs)}
            cells.append(f"{v:.2f} [{ci[0]:.2f},{ci[1]:.2f}] ({acc_dir:.2f}/{len(dirs)})")
        L.append(f"| {ev} | " + " | ".join(cells) + " |")
    base = float(np.mean([a["rater"] == "equal" for a in rated]))
    L += ["", f"Baseline \"always tie\": {base:.2f}.", ""]

    # C. take-over
    to = {}
    for a in ans:
        for pid, yes in a["takeover"].items():
            to.setdefault((a["scene"], pid), []).append(bool(yes))
    plans = sorted(to)
    yes = [p for p in plans if np.mean(to[p]) > 0.5]
    L += ["## C. Plans the rater would take over", "", f"{len(yes)} of {len(plans)} plans.", "",
          "| scene | planner | PDMS | PDMS safety terms | IE | IE pct among the scene's 3 plans |", "|---|---|---|---|---|---|"]
    res["takeover"] = []
    for sid, pid in yes:
        s = key["scenes"][sid]
        ie = s["scores"]["ie"]["safety"]
        rank = sorted(ie.values()).index(ie[pid]) + 1 if np.isfinite(ie[pid]) else None
        row = {"scene": sid, "planner": s["plans"][pid], "pdms": s["scores"]["pdms"]["safety"][pid],
               "pdms_terms": s["scores"]["pdms_terms"]["safety"][pid], "ie": ie[pid], "ie_rank_low_to_high": rank}
        res["takeover"].append(row)
        L.append(f"| {sid} | {row['planner']} | {row['pdms']:.1f} | {row['pdms_terms']:.0f} | {row['ie']:.1f} | {rank}/3 |")
    for ev in ("pdms", "ie"):
        lowest = [r for r in res["takeover"] if key["scenes"][r["scene"]]["scores"][ev]["safety"][
            [p for p, n in key["scenes"][r["scene"]]["plans"].items() if n == r["planner"]][0]] == min(
            key["scenes"][r["scene"]]["scores"][ev]["safety"].values())]
        L.append(f"\n{ev}: taken-over plan is that scene's lowest-scored plan in {len(lowest)}/{len(yes)} cases.")

    # D. rater vs PDMS direction
    L += ["", "## D. Rater-decisive pairs where PDMS points the other way", "",
          "| pair | rater's safer plan | other | PDMS (safer, other) | IE (safer, other) | rater note |", "|---|---|---|---|---|---|"]
    for a in rated:
        if a["rater"] == "equal":
            continue
        g = gap(key, a["item"], "pdms")
        ab = a["item"].split("_")[1]
        pdms_pick = ab[0] if g > 0 else ab[1] if g < 0 else None
        if pdms_pick and pdms_pick != a["rater"]:
            s = key["scenes"][a["scene"]]
            w, o = a["rater"], [c for c in ab if c != a["rater"]][0]
            P, I = s["scores"]["pdms"]["safety"], s["scores"]["ie"]["safety"]
            L.append(f"| {a['item']} | {s['plans'][w]} | {s['plans'][o]} | {P[w]:.1f}, {P[o]:.1f} | {I[w]:.1f}, {I[o]:.1f} | {a.get('note', '')} |")

    (OUT / f"{args.out}.json").write_text(json.dumps(res, indent=1))
    (OUT / f"{args.out}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
