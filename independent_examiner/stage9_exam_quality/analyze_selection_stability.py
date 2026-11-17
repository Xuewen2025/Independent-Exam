"""
independent_examiner/stage9_exam_quality/analyze_selection_stability.py

Stage 14 (optional reliability control): run the composer several times
(independent_examiner/stage6_exam_composition/compose_goal_exam.py --repeats N) and measure how stable its
decisions are. Purely descriptive -- nothing is re-composed or chosen here.

Per goal, over all runs of a group:
  common exam      pairwise Jaccard of the selected metric sets (mean/min),
                   exact-agreement rate over run pairs, modal exam + frequency,
                   per-facet modal-metric frequency
  extension        per planner, mean pairwise Jaccard
  lineage          per (planner, metric): share of runs agreeing with the modal
                   final include/exclude decision
  redundancy       per pair: share of runs agreeing with the modal hard-conflict
                   flag; std of the semantic score
  coverage         per (metric, facet): std of C(f, m) and agreement of C >= tau_f
  scenarios        per metric: mean pairwise Jaccard of the assigned families

Usage:
    PYTHONPATH=. python independent_examiner/stage9_exam_quality/analyze_selection_stability.py --group <group id>
    PYTHONPATH=. python independent_examiner/stage9_exam_quality/analyze_selection_stability.py --runs <run_a>,<run_b>[,...]
Outputs: case1_navsim/results/quantitative/goal_exam/stability/<name>.{json,md}
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402

EXAMS_DIR = RESULTS_ROOT / "goal_exam" / "exams"
OUT_DIR = RESULTS_ROOT / "goal_exam" / "stability"


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def pairwise(values, fn):
    pairs = list(itertools.combinations(values, 2))
    return [fn(x, y) for x, y in pairs]


def modal_agreement(values) -> float:
    return Counter(values).most_common(1)[0][1] / len(values)


def analyze_goal(records):
    common = [tuple(sorted(s["metric"] for s in r["common_exam"]["selection"])) for r in records]
    jac = pairwise(common, jaccard)
    modal, freq = Counter(common).most_common(1)[0]
    facet_modal = {}
    for f in sorted({s["facet"] for r in records for s in r["common_exam"]["selection"]}):
        picks = [next((s["metric"] for s in r["common_exam"]["selection"] if s["facet"] == f), None) for r in records]
        m, c = Counter(picks).most_common(1)[0]
        facet_modal[f] = {"modal_metric": m, "frequency": c / len(records), "picks": picks}

    extension = {}
    for p in sorted(records[0].get("independent_extension", {})):
        sets = [[s["metric"] for s in r["independent_extension"][p]["selection"]] for r in records]
        extension[p] = {"mean_pairwise_jaccard": statistics.mean(pairwise(sets, jaccard)), "selections": sets}

    lineage = None
    if all(r.get("lineage") for r in records):
        agree = {}
        for p in records[0]["lineage"]:
            for m in records[0]["lineage"][p]:
                agree[f"{p}/{m}"] = modal_agreement([r["lineage"][p][m]["final_decision"] for r in records])
        lineage = {"mean_decision_agreement": statistics.mean(agree.values()), "per_item": agree}

    red = None
    if all(r.get("redundancy") for r in records):
        per_pair = {}
        for k in records[0]["redundancy"]["semantic"]:
            flags = [r["redundancy"]["semantic"][k]["hard_conflict"] for r in records]
            scores = [r["redundancy"]["semantic"][k]["redundancy"] for r in records]
            per_pair[k] = {"hard_conflict_agreement": modal_agreement(flags), "score_std": statistics.pstdev(scores)}
        red = {
            "mean_hard_conflict_agreement": statistics.mean(v["hard_conflict_agreement"] for v in per_pair.values()),
            "mean_score_std": statistics.mean(v["score_std"] for v in per_pair.values()),
            "per_pair": per_pair,
        }

    cov = {}
    tau = records[0].get("tau_f")
    for m in records[0]["coverage"]:
        for f in records[0]["coverage"][m]:
            vals = [r["coverage"][m][f] for r in records]
            cov[f"{m}/{f}"] = {"std": statistics.pstdev(vals), "above_tau_agreement": modal_agreement([v >= tau for v in vals]) if tau is not None else None}
    scen = {m: statistics.mean(pairwise([r["scenario_assignment"][m] for r in records], jaccard)) for m in records[0]["scenario_assignment"]}

    return {
        "n_runs": len(records),
        "common_exam": {
            "mean_pairwise_jaccard": statistics.mean(jac),
            "min_pairwise_jaccard": min(jac),
            "exact_agreement_rate": statistics.mean(1.0 if x == y else 0.0 for x, y in itertools.combinations(common, 2)),
            "modal_exam": list(modal),
            "modal_frequency": freq / len(records),
            "per_facet": facet_modal,
            "selections": [list(c) for c in common],
        },
        "independent_extension": extension,
        "lineage": lineage,
        "redundancy": red,
        "coverage": {"mean_std": statistics.mean(v["std"] for v in cov.values()), "per_item": cov},
        "scenario_assignment": {"mean_pairwise_jaccard": statistics.mean(scen.values()), "per_metric": scen},
    }


def render(name, runs, result) -> str:
    lines = [f"# Composer selection stability: {name}", "", f"- runs ({len(runs)}): " + ", ".join(f"`{r}`" for r in runs), ""]
    lines += ["| goal | common Jaccard (mean/min) | exact agreement | modal exam (freq) | lineage agreement | hard-conflict agreement | coverage std |", "|---|---|---|---|---|---|---|"]
    for goal, g in result.items():
        c = g["common_exam"]
        lin = f"{g['lineage']['mean_decision_agreement']:.2f}" if g["lineage"] else "n/a"
        red = f"{g['redundancy']['mean_hard_conflict_agreement']:.2f}" if g["redundancy"] else "n/a"
        lines.append(
            f"| {goal} | {c['mean_pairwise_jaccard']:.2f} / {c['min_pairwise_jaccard']:.2f} | {c['exact_agreement_rate']:.2f} | "
            f"{', '.join(c['modal_exam'])} ({c['modal_frequency']:.2f}) | {lin} | {red} | {g['coverage']['mean_std']:.3f} |"
        )
    lines.append("")
    for goal, g in result.items():
        lines += [f"## {goal}", ""]
        for f, v in g["common_exam"]["per_facet"].items():
            lines.append(f"- {f}: modal `{v['modal_metric']}` ({v['frequency']:.2f}); picks {v['picks']}")
        for p, v in g["independent_extension"].items():
            lines.append(f"- extension {p}: mean Jaccard {v['mean_pairwise_jaccard']:.2f}; {v['selections']}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--group", help="case1_navsim/results/quantitative/goal_exam/exams/groups/<group>.json")
    g.add_argument("--runs", help="comma list of exam run ids")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    if args.group:
        with open(EXAMS_DIR / "groups" / f"{args.group}.json") as f:
            runs = json.load(f)["runs"]
        name = args.name or args.group
    else:
        runs = args.runs.split(",")
        name = args.name or f"runs_{len(runs)}_{runs[0]}"
    if len(runs) < 2:
        sys.exit("selection stability needs at least 2 runs")

    result = {}
    goals = sorted({p.name for r in runs for p in (EXAMS_DIR / r).iterdir() if (p / "composition_record.json").exists()})
    for goal in goals:
        records = []
        for r in runs:
            with open(EXAMS_DIR / r / goal / "composition_record.json") as f:
                rec = json.load(f)
            with open(EXAMS_DIR / r / "composer_config.json") as f:
                rec["tau_f"] = json.load(f)["config"]["thresholds"]["facet_coverage"]
            records.append(rec)
        result[goal] = analyze_goal(records)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"{name}.json", "w") as f:
        json.dump({"name": name, "runs": runs, "goals": result}, f, indent=2)
    md = render(name, runs, result)
    (OUT_DIR / f"{name}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
