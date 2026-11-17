"""
independent_examiner/stage8_scoring/profile_builder.py

Stage 18 planner capability report: General (PDMS) + one block per goal
exam (goal score, facet scores, evidence matrix, supplementary
extension) + diagnostics (planner_raw comfort, plan-execution
discrepancy). Rendered as JSON (machine) and Markdown (human).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _fmt(x, nd=1) -> str:
    if isinstance(x, str):
        return x
    if x is None:
        return "n/a"
    return f"{x:.{nd}f}"


def _conf(c) -> str:
    if isinstance(c, dict):
        return f"{c['exam_confidence']:.2f}"
    return _fmt(c)


def _ci(r: Optional[Dict[str, float]], scale: float = 1.0, nd: int = 1) -> str:
    if not r:
        return "n/a"
    if "ci_low" not in r:
        return _fmt(scale * r["point"], nd)
    return f"{_fmt(scale * r['point'], nd)} [{_fmt(scale * r['ci_low'], nd)}, {_fmt(scale * r['ci_high'], nd)}]"


def _groups(groups) -> str:
    return " > ".join("{" + ", ".join(g) + "}" if len(g) > 1 else g[0] for g in groups) if groups else "n/a"


def render_robustness(rob: Dict[str, Any], planners: List[str]) -> List[str]:
    prm = rob["params"]
    lines = [
        "## Robustness (supplementary; GoalScore above is unchanged)",
        "",
        f"- 95% CI: {prm['n_boot']} bootstrap draws resampling LOGS (seed {prm['seed']}). "
        "Groups: planners ordered by score; a new group starts only when the next planner is significantly below every member of the current one (two-sided 5%).",
        "",
    ]
    if "safety" in rob:
        r = rob["safety"]
        q = int(round(100 * prm["tail_q"]))
        lines += [
            "### Safety: mean vs tail",
            "",
            f"CVaR{q} = mean normalized score of each planner's worst {q}% scenes (per metric x family, then averaged like GoalScore; higher = better). "
            f"Tail rate = share of scenes worse than the reference population's worst {q}% (reference = {q}%; lower = better).",
            "",
            f"| planner | safety score [CI] | CVaR{q} | tail rate % [CI] |",
            "|---|---|---|---|",
        ]
        for p in planners:
            if p in r["goal_score"]:
                lines.append(f"| {p} | {_ci(r['goal_score'][p])} | {_fmt(r['cvar'][p]['point'])} | {_ci(r['tail_rate'][p])} |")
        lines += ["", f"- safety score groups: {_groups(r.get('goal_score_groups'))}", f"- tail rate groups (best first): {_groups(r.get('tail_rate_groups'))}", ""]
    if "comfort" in rob:
        r = rob["comfort"]
        lines += [
            "### Comfort: competence-gated",
            "",
            f"Gate: NC = 1, DAC = 1, EP >= {prm['ep_min']} (official PDMS sub-scores of the same scene). "
            f"own = each planner on its own passing scenes; joint = the {r['joint_gate_scenes']} scenes that all of "
            f"{', '.join(prm['gate_planners'])} pass (identical scene set).",
            "",
            "| planner | gate pass rate | comfort (ungated) [CI] | comfort gated-own [CI] | comfort gated-joint [CI] |",
            "|---|---|---|---|---|",
        ]
        for p in planners:
            if p in r["goal_score"]:
                lines.append(
                    f"| {p} | {_fmt(100 * r['gate_pass_rate'].get(p, float('nan')))}% | {_ci(r['goal_score'][p])} | "
                    f"{_ci(r['gated_own'].get(p))} | {_ci(r['gated_joint'].get(p)) if p in prm['gate_planners'] else 'not in joint set'} |"
                )
        lines += [
            "",
            f"- ungated groups: {_groups(r.get('goal_score_groups'))}",
            f"- gated-own groups: {_groups(r.get('gated_own_groups'))}",
            f"- gated-joint groups: {_groups(r.get('gated_joint_groups'))}",
            "",
            "Controller share (median per scene; raw = planner waypoints, sim = official LQR + bicycle execution, scored):",
            "",
            "| planner | lon jerk raw / sim / added | lat jerk raw / sim / added | heading jitter raw / sim / added |",
            "|---|---|---|---|",
        ]
        for p in planners:
            c = r["controller_share"].get(p, {})
            cells = [
                f"{c[m]['raw_median']:.3g} / {c[m]['sim_median']:.3g} / {c[m]['added_median']:+.3g}" if m in c else "n/a"
                for m in ("lon_jerk_rms", "lat_jerk_rms", "heading_jitter")
            ]
            lines.append(f"| {p} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def render_markdown(profiles: List[Dict[str, Any]], meta: Dict[str, Any], robustness: Optional[Dict[str, Any]] = None) -> str:
    lines = [f"# Goal Exam report ({meta['split']})", ""]
    if meta.get("is_debug"):
        lines += ["**DEBUG SPLIT -- software validation only, NOT a benchmark result.**", ""]
    lines += [
        f"- calibration: `{meta['calibration_id']}` (frozen; reference = CV, EgoMLP, TransFuser, human, PDM-Closed; anchors never ranked)",
        f"- exam run: `{meta['exam_run']}`  (composer model: {meta.get('composer_model')})",
    ]
    if meta.get("frozen_exam"):
        fz = meta["frozen_exam"]
        lines.append(f"- frozen exam: `{fz['exam_id']}` {fz['version']} (sha256 `{fz['sha256'][:16]}…`, verified against the manifest before scoring)")
    lines += [
        f"- scored scenes: {meta.get('number_of_scenes')} ({meta.get('scored_side', 'all')}; scene split: {meta.get('scene_split')})",
        "- Goal scores use the common exam only; independent extensions are supplementary.",
        "- Exam confidence C_g = C_facet x C_scenario x C_method [x C_stability for frozen exams] (common exam; see goal_exam/evaluator/scorer.py). "
        "Precision (95% log-bootstrap CI half-width) and the separable-pair rate are reported separately, not multiplied in.",
        "",
    ]
    goals = sorted({g for p in profiles for g in p["goals"]})
    for goal in goals:
        facets = list(next(p for p in profiles if goal in p["goals"])["goals"][goal]["facet_scores"])
        lines += [
            f"## {goal.capitalize()}",
            "",
            "| planner | PDMS | " + f"{goal} score | exam confidence | " + " | ".join(facets) + " |",
            "|---" * (4 + len(facets)) + "|",
        ]
        for p in profiles:
            g = p["goals"].get(goal)
            if g is None:
                continue
            why = g["not_comparable_facets"] + (["progress_limited"] if (g.get("progress_gate") or {}).get("progress_limited") else [])
            nc = "" if g.get("comparable", True) else " (not comparable: " + ", ".join(why) + ")"
            lines.append(
                f"| {p['planner']} | {_fmt(p['general']['pdms'], 3)} | {_fmt(g['goal_score'])}{nc} | {_conf(g.get('exam_confidence'))} | "
                + " | ".join(_fmt(g["facet_scores"][f]) for f in facets)
                + " |"
            )
        lines.append("")
        gated = [(p["planner"], p["goals"][goal]["progress_gate"]) for p in profiles if (p["goals"].get(goal) or {}).get("progress_gate")]
        if gated:
            ref = gated[0][1]["reference_pass_rate"]
            lines += [f"Progress gate (IE v2): a scene is scored only if the executed path reaches the gate ratio of the logged human path; "
                      f"frozen reference pass rate {ref:.3f}.", "",
                      "| planner | gate pass rate | C_progress | progress_limited |", "|---|---|---|---|"]
            lines += [f"| {pl} | {pg['pass_rate']:.3f} | {pg['C_progress']:.2f} | {'yes' if pg['progress_limited'] else 'no'} |" for pl, pg in gated]
            lines.append("")
        conf = [(p["planner"], p["goals"][goal]["exam_confidence"]) for p in profiles if goal in p["goals"] and isinstance(p["goals"][goal].get("exam_confidence"), dict)]
        if conf:
            lines += [
                "| planner | C_facet | C_scenario | C_method | C_stability | precision (CI half-width) | score range over member runs | uncovered facets | families without evidence |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for name, c in conf:
                g = next(p for p in profiles if p["planner"] == name)["goals"][goal]
                prec = f"±{g['precision']['ci_half_width']:.2f}" if g.get("precision") else "n/a"
                rng = f"{g['seed_score_range']['min']:.1f} – {g['seed_score_range']['max']:.1f}" if g.get("seed_score_range") else "n/a"
                lines.append(
                    f"| {name} | {c['C_facet']:.2f} | {c['C_scenario']:.2f} | {c['C_method']:.2f} | {_fmt(c.get('C_stability'), 2)} | {prec} | {rng} | "
                    f"{', '.join(c['uncovered_facets']) or '-'} | {', '.join(c['scenario_families_missing']) or '-'} |"
                )
            lines.append("")
        sep = (meta.get("exam_separability") or {}).get(goal)
        if sep:
            lines += [f"- exam separable-pair rate: {sep['separable_pair_rate']:.2f} ({sum(sep['separable'].values())}/{sep['n_pairs']} planner pairs; {sep['rule']})", ""]
        red = next((p["goals"][goal].get("redundancy") for p in profiles if goal in p["goals"] and p["goals"][goal].get("redundancy")), None)
        if red:
            lines += ["Common-exam redundancy (reported separately, never blended):", "", "| pair | R_semantic | relation | R_empirical (abs Spearman) |", "|---|---|---|---|"]
            for key, sem in red["semantic"].items():
                emp = red["empirical"].get(key) if red.get("empirical") else None
                lines.append(f"| {key.replace('|', ' vs ')} | {sem['redundancy']:.2f} | {sem['relation']} | {_fmt(emp, 2)} |")
            lines.append("")
        for p in profiles:
            g = p["goals"].get(goal)
            if g is None:
                continue
            lines += [f"### {p['planner']} -- evidence matrix (raw mean / normalized score per family)", ""]
            for part in ("common_exam", "independent_extension"):
                for r in g[part]:
                    tag = "common" if part == "common_exam" else "extension"
                    cells = []
                    for fam, e in r["families"].items():
                        if "raw_mean" in e:
                            cells.append(f"{fam}: {e['raw_mean']:.3g} / {100 * e['normalized_mean']:.0f} (n={e['n_defined']})")
                        else:
                            cells.append(f"{fam}: undefined (n={e['n_scenes']})")
                    lines.append(f"- [{tag}] **{r['metric']}** ({r['facet']}) score {100 * r['score']:.1f} -- " + "; ".join(cells))
            lines.append("")
    if robustness:
        lines += render_robustness(robustness, [p["planner"] for p in profiles])
    lines += ["## Diagnostics (not scored)", "", "| planner | exec ADE [m] | exec max lat dev [m] | exec speed RMSE [m/s] | raw lon jerk RMS | sim lon jerk RMS |", "|---|---|---|---|---|---|"]
    for p in profiles:
        d = p["diagnostics"]
        lines.append(
            f"| {p['planner']} | {_fmt(d['exec_ade_m']['mean'], 3)} | {_fmt(d['exec_max_lateral_dev_m']['mean'], 3)} | "
            f"{_fmt(d['exec_speed_rmse_mps']['mean'], 3)} | {_fmt(d.get('raw__lon_jerk_rms', {}).get('mean', float('nan')), 3)} | {_fmt(p['sim_lon_jerk_rms_mean'], 3)} |"
        )
    return "\n".join(lines) + "\n"


def write_reports(profiles: List[Dict[str, Any]], meta: Dict[str, Any], out_dir: Path, robustness: Optional[Dict[str, Any]] = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in profiles:
        with open(out_dir / f"{p['planner']}.json", "w") as f:
            json.dump(p, f, indent=2)
    with open(out_dir / "report.md", "w") as f:
        f.write(render_markdown(profiles, meta, robustness))
    if robustness:
        with open(out_dir / "robustness.json", "w") as f:
            json.dump(robustness, f, indent=2)
    with open(out_dir / "report_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
