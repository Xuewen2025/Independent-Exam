"""
case1_navsim/experiments/exp1_external_validity_analysis.py

Pre-registered analysis of experiment 1 (case1_navsim/results/quantitative/exp1_external_validity/PREREGISTRATION.md).
Written before any rating was collected; do not change it after seeing data (exploratory additions go elsewhere).

Input: one or more answer sources
    <dir>     an ArtifactData export (ratings/<uid>.json + ratings/<uid>/a/<item>.json)
    <file>    an answer code pasted by a rater without write access ({"study": "exp1", "answers": {...}})
Output: Q/exp1_external_validity/results.{json,md}

Usage:
    PYTHONPATH=. python case1_navsim/experiments/exp1_external_validity_analysis.py <export_dir_or_code_file> [...]
        [--exclude-rater <uid or alias>] [--single-rater [--interim]]

Amendment v4 (single rater, written before any analysis was run on real answers):
    --single-rater  the label is the one valid rater's pick (equal / cannot tell -> no label); take-over from that
                    rater's vote. Krippendorff alpha and the noise ceiling are undefined. Output: results_single.{json,md}.
    --interim       also keep sessions that are not finished yet, unless their gold pairs already fail the gate.
                    Preview only; the reported result uses finished sessions.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT  # noqa: E402

OUT = RESULTS_ROOT / "exp1_external_validity"
EVALUATORS = ("pdms", "pdms_terms", "ade", "fixed_classic", "fixed_allbank", "ie", "ie_v2", "ie_v3", "ie_v6", "ie_v7")  # ie_v2: descriptive; ie_v3: descriptive since v6; ie_v6: H5 (amendment v6); ie_v7: H6 (amendment v7)
H5_EVALUATORS = (("ie_v6", "confirmatory (amendment v6)"), ("ie_v3", "descriptive (amendment v5 evaluator, superseded by v6)"))
H5_FIRST_SESSION = 2  # amendment v5: H5 uses the rater's sessions 3-6 only (0-based 2..5); sessions 1-2 were the development set
H6_EVALUATORS = (("ie_v7", "confirmatory (amendment v7)"),)
H6_FIRST_SESSION = 3  # amendment v7: H6 uses sessions 4-6 only (0-based 3..5); session 3 motivated the collision gate
GOALS = ("safety",)  # v3: the study is narrowed to safety (comfort question dropped before any rating)
N_BOOT, SEED = 2000, 0
GOLD_MIN_CORRECT, GOLD_MAX_WRONG = 3, 1
GOLD_PER_SESSION = 5


# ----------------------------------------------------------------------------------- loading
def load_raters(sources):
    """[{rater, alias, answers: {item: record}}]"""
    raters = []
    for src in map(Path, sources):
        if src.is_dir():
            root = src / "ratings" if (src / "ratings").is_dir() else src
            for prof in sorted(root.glob("*.json")):
                uid = prof.stem
                p = json.load(open(prof))
                p = p.get("data", p)
                ans = {}
                for f in sorted((root / uid / "a").glob("*.json")):
                    r = json.load(open(f))
                    r = r.get("data", r)
                    ans[r["item"]] = r
                raters.append({"rater": uid, "alias": p.get("alias", ""), "answers": ans})
        else:
            c = json.load(open(src))
            assert c.get("study") == "exp1", f"{src}: not an exp1 answer code"
            raters.append({"rater": f"code:{c.get('alias', src.stem)}", "alias": c.get("alias", ""), "answers": c["answers"]})
    return raters


def valid_sessions(rater, key, interim=False):
    """{session: (valid, n_correct, n_wrong)} from the gold pairs (targeted question only).
    interim: a session with fewer than GOLD_PER_SESSION gold answers so far is kept while it can still pass."""
    per = defaultdict(lambda: [0, 0, 0])
    for r in rater["answers"].values():
        per[r["session"]]
    for item, r in rater["answers"].items():
        sid = item.split("_")[0]
        g = key["gold"].get(sid)
        if g is None:
            continue
        pick = r[f"{g['question']}_pick"]
        per[r["session"]][2] += 1
        if pick == g["known_better"]:
            per[r["session"]][0] += 1
        elif pick in ("x", "y"):
            per[r["session"]][1] += 1

    def ok(c, w, n):
        if interim and n < GOLD_PER_SESSION:
            return w <= GOLD_MAX_WRONG and c + (GOLD_PER_SESSION - n) >= GOLD_MIN_CORRECT
        return c >= GOLD_MIN_CORRECT and w <= GOLD_MAX_WRONG

    return {s: (ok(c, w, n), c, w) for s, (c, w, n) in per.items()}


# ----------------------------------------------------------------------------------- labels
def labels(raters, key, min_votes=2, interim=False):
    """{goal: {item: label in plan ids or None}}, votes, and per-plan take-over majority."""
    votes = {g: defaultdict(list) for g in GOALS}
    takeover = defaultdict(list)
    for rt in raters:
        ok = {s for s, (v, _, _) in valid_sessions(rt, key, interim).items() if v}
        for item, r in rt["answers"].items():
            sid = item.split("_")[0]
            if sid not in key["scenes"] or r["session"] not in ok:
                continue
            for g in GOALS:
                votes[g][item].append(r[f"{g}_pick"])
            for pid, yes in r["takeover"].items():
                takeover[(sid, pid)].append(bool(yes))
    lab = {}
    for g in GOALS:
        lab[g] = {}
        for item, vs in votes[g].items():
            c = Counter(v for v in vs if v not in ("equal", "cant"))
            top = c.most_common(1)
            lab[g][item] = top[0][0] if top and top[0][1] >= min_votes else None
    to = {k: (np.mean(v) > 0.5) for k, v in takeover.items() if len(v) >= min_votes}
    return lab, votes, to


def pair_diff(key, item, ev, goal):
    """S_A - S_B for the pair. Amendment v6: an evaluator with pairwise exams (ie_v6) stores the margin of the pair's own
    exam in scene["pair_diff"][ev][goal][ab]; all others take the difference of the per-plan scene scores."""
    sid, ab = item.split("_")
    sc = key["scenes"][sid]
    if ev in sc.get("pair_diff", {}):
        return sc["pair_diff"][ev][goal][ab]
    s = sc["scores"][ev][goal]
    return s[ab[0]] - s[ab[1]]


def pair_acc(key, item, label, ev, goal):
    a = item.split("_")[1][0]
    d = pair_diff(key, item, ev, goal)
    if not np.isfinite(d) or d == 0:
        return 0.5, False
    return float((d > 0) == (label == a)), True


# ----------------------------------------------------------------------------------- statistics
def cell_of(key, item):
    sid, ab = item.split("_")
    return f"safe{int(key['scenes'][sid]['pair_cells'][ab]['safety_disagree'])}"


def cell_counts(key):
    """Population pair counts by safety-disagreement cell (the stored cells also split by comfort; summed out)."""
    out = defaultdict(int)
    for c, n in key["population_cells"]["counts"].items():
        out[c.split("_")[0]] += n
    return out


def post_stratified(key, rows):
    """rows: [(item, acc)] -> post-stratified mean over the population cells (cells with no row are dropped and renormalised)."""
    counts = cell_counts(key)
    by = defaultdict(list)
    for item, a in rows:
        by[cell_of(key, item)].append(a)
    w = {c: counts[c] for c in by}
    tot = sum(w.values())
    return float(sum(w[c] / tot * np.mean(v) for c, v in by.items())) if tot else float("nan")


def boot(key, items, stat):
    """95% CI of stat(items) by resampling scenes."""
    rng = np.random.default_rng(SEED)
    by = defaultdict(list)
    for it in items:
        by[it.split("_")[0]].append(it)
    sids = list(by)
    vals = []
    for _ in range(N_BOOT):
        pick = rng.choice(len(sids), len(sids), replace=True)
        vals.append(stat([it for k in pick for it in by[sids[k]]]))
    vals = np.array(vals, dtype=float)
    return vals


def krippendorff_nominal(units):
    """units: list of lists of nominal values (>= 2 per unit)."""
    units = [u for u in units if len(u) >= 2]
    if not units:
        return float("nan")
    cats = sorted({v for u in units for v in u})
    idx = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))
    for u in units:
        m = len(u)
        for a, b in itertools.permutations(range(m), 2):
            o[idx[u[a]], idx[u[b]]] += 1.0 / (m - 1)
    n = o.sum()
    nc = o.sum(1)
    do = n - np.trace(o)
    de = (n * n - (nc ** 2).sum()) / (n - 1)
    return float(1 - do / de) if de else float("nan")


def bradley_terry(wins, players, iters=500):
    """MM algorithm; wins[(i, j)] = times i beat j. Returns strengths."""
    p = np.ones(len(players))
    for _ in range(iters):
        new = np.zeros_like(p)
        for i in range(len(players)):
            w = sum(wins.get((i, j), 0) for j in range(len(players)))
            den = sum((wins.get((i, j), 0) + wins.get((j, i), 0)) / (p[i] + p[j]) for j in range(len(players)) if j != i)
            new[i] = w / den if den else p[i]
        p = np.maximum(new, 1e-9)
        p /= p.sum()
    return p


# ----------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--exclude-rater", action="append", default=[])
    ap.add_argument("--single-rater", action="store_true", help="amendment v4: one rater, label = that rater's pick")
    ap.add_argument("--interim", action="store_true", help="also keep unfinished sessions that can still pass the gold gate")
    args = ap.parse_args()
    key = json.load(open(OUT / "key.json"))
    evaluators = [ev for ev in EVALUATORS if all(ev in s["scores"] for s in key["scenes"].values())]
    raters = [r for r in load_raters(args.sources) if r["rater"] not in args.exclude_rater and r["alias"] not in args.exclude_rater]
    if args.single_rater:
        assert len(raters) == 1, f"--single-rater needs exactly one rater, got {[r['alias'] or r['rater'] for r in raters]}"
    min_votes = 1 if args.single_rater else 2
    tag = ("_single" if args.single_rater else "") + ("_interim" if args.interim else "")
    res = {"raters": [], "goals": {}, "mode": {"single_rater": args.single_rater, "interim": args.interim}}
    for rt in raters:
        vs = valid_sessions(rt, key, args.interim)
        res["raters"].append({"rater": rt["rater"], "alias": rt["alias"], "n_answers": len(rt["answers"]),
                              "sessions": {str(s): {"valid": v, "gold_correct": c, "gold_wrong": w} for s, (v, c, w) in sorted(vs.items())},
                              "median_seconds": float(np.median([r["seconds"] for r in rt["answers"].values()])) if rt["answers"] else None})
    lab, votes, to = labels(raters, key, min_votes, args.interim)
    planners = sorted({p for s in key["scenes"].values() for p in s["plans"].values()})
    for g in GOALS:
        items = [it for it, l in lab[g].items() if l is not None]
        all_items = list(lab[g])
        out = {"n_pairs_rated": len(all_items), "n_labelled": len(items),
               "no_consensus_by_stratum": {st: float(np.mean([lab[g][it] is None for it in all_items if key["scenes"][it.split("_")[0]]["stratum"] == st] or [np.nan]))
                                           for st in ("R", "D_safe")},
               "krippendorff_alpha": krippendorff_nominal([[v if v != "cant" else None for v in vs if v != "cant"] for vs in votes[g].values()]),
               "evaluators": {}}
        for ev in evaluators:
            def acc_rows(its, ev=ev):
                return [(it, pair_acc(key, it, lab[g][it], ev, g)[0]) for it in its]
            rows = acc_rows(items)
            dec = [pair_acc(key, it, lab[g][it], ev, g)[1] for it in items]
            bs = boot(key, items, lambda its: post_stratified(key, acc_rows(its)))
            no_cv = [it for it in items if "constant_velocity" not in [key["scenes"][it.split("_")[0]]["plans"][c] for c in it.split("_")[1]]]
            covered = [it for it in items if all(np.isfinite(key["scenes"][it.split("_")[0]]["scores"]["ie"][g][c]) for c in it.split("_")[1])]
            out["evaluators"][ev] = {
                "acc_poststrat": post_stratified(key, rows), "ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                "decisive_rate": float(np.mean(dec)) if dec else float("nan"),
                "acc_by_stratum": {st: float(np.mean([a for it, a in rows if key["scenes"][it.split("_")[0]]["stratum"] == st] or [np.nan])) for st in ("R", "D_safe")},
                "acc_without_cv": post_stratified(key, acc_rows(no_cv)),
                "acc_ie_covered": post_stratified(key, acc_rows(covered)),
            }
        # H1 / H2: IE vs PDMS on disagreement pairs
        dis = [it for it in items if key["scenes"][it.split("_")[0]]["pair_cells"][it.split("_")[1]][f"{g}_disagree"]]
        k_ie = sum(pair_acc(key, it, lab[g][it], "ie", g)[0] == 1 for it in dis)
        bs = boot(key, dis, lambda its: np.mean([pair_acc(key, it, lab[g][it], "ie", g)[0] for it in its]) if its else np.nan)
        out["ie_vs_pdms_disagreement"] = {"n": len(dis), "ie_right": int(k_ie), "p_hat": k_ie / len(dis) if dis else float("nan"),
                                          "ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                                          "p_boot_one_sided": float(np.mean(bs <= 0.5)),
                                          "p_binom_one_sided": float(stats.binomtest(k_ie, len(dis), 0.5, alternative="greater").pvalue) if dis else float("nan")}
        # H5 (amendment v5; evaluator replaced by ie_v6 in amendment v6): IE vs PDMS on labelled pairs from sessions >=
        # H5_FIRST_SESSION where the two order the pair in opposite directions (both decisive). One-sided cluster bootstrap
        # over scenes; exact binomial as a check. Only the "confirmatory" evaluator is the H5 test.
        # H6 (amendment v7): the same test for ie_v7 on sessions >= H6_FIRST_SESSION.
        def sgn(it, ev):
            d = pair_diff(key, it, ev, g)
            return 0 if not np.isfinite(d) else int(np.sign(d))

        for hyp, first, sess_lab, h5ev, role in ([("h5", H5_FIRST_SESSION, "3_6", e, r) for e, r in H5_EVALUATORS]
                                                 + [("h6", H6_FIRST_SESSION, "4_6", e, r) for e, r in H6_EVALUATORS]):
            if h5ev not in evaluators:
                continue
            late = {it for it in items if all(r["answers"][it]["session"] >= first for r in raters if it in r["answers"])}
            dis5 = [it for it in sorted(late) if sgn(it, h5ev) * sgn(it, "pdms") == -1]
            k5 = sum(pair_acc(key, it, lab[g][it], h5ev, g)[0] == 1 for it in dis5)
            bs5 = boot(key, dis5, lambda its, h5ev=h5ev: np.mean([pair_acc(key, it, lab[g][it], h5ev, g)[0] for it in its]) if its else np.nan)
            out[f"{hyp}_{h5ev}_vs_pdms_sessions_{sess_lab}"] = {
                "hypothesis": hyp.upper(), "sessions": sess_lab.replace("_", "-"), "evaluator": h5ev, "role": role,
                "n_labelled_late": len(late), "n": len(dis5), "right": int(k5), "p_hat": k5 / len(dis5) if dis5 else float("nan"),
                "ci95": [float(np.nanpercentile(bs5, 2.5)), float(np.nanpercentile(bs5, 97.5))] if dis5 else [float("nan")] * 2,
                "p_boot_one_sided": float(np.mean(bs5 <= 0.5)) if dis5 else float("nan"),
                "p_binom_one_sided": float(stats.binomtest(k5, len(dis5), 0.5, alternative="greater").pvalue) if dis5 else float("nan")}
        # noise ceiling: each rater vs the majority of the other two, where those two agree on a plan
        agree = []
        for item, vs in votes[g].items():
            if len(vs) != 3:
                continue
            for i in range(3):
                o = [vs[j] for j in range(3) if j != i]
                if o[0] == o[1] and o[0] not in ("equal", "cant") and vs[i] not in ("cant",):
                    agree.append(vs[i] == o[0])
        out["noise_ceiling"] = float(np.mean(agree)) if agree else float("nan")
        # planner level: Bradley-Terry on labels vs each evaluator's mean score over the study scenes
        wins = Counter()
        for it in items:
            sid, ab = it.split("_")
            pl = key["scenes"][sid]["plans"]
            w = lab[g][it]
            l = ab[1] if w == ab[0] else ab[0]
            wins[(planners.index(pl[w]), planners.index(pl[l]))] += 1
        bt = bradley_terry(wins, planners)
        out["planner_bt"] = dict(zip(planners, map(float, bt)))
        for ev in evaluators:
            ms = defaultdict(list)
            for s in key["scenes"].values():
                for pid, p in s["plans"].items():
                    v = s["scores"][ev][g][pid]
                    if np.isfinite(v):
                        ms[p].append(v)
            m = [np.mean(ms[p]) if ms[p] else np.nan for p in planners]
            tau = stats.kendalltau(bt, m, nan_policy="omit")
            pp = [(i, j) for i, j in itertools.combinations(range(len(planners)), 2) if np.isfinite(m[i]) and np.isfinite(m[j])]
            out["evaluators"][ev]["kendall_tau"] = float(tau.statistic)
            out["evaluators"][ev]["planner_pair_acc"] = float(np.mean([(bt[i] > bt[j]) == (m[i] > m[j]) for i, j in pp]))
        res["goals"][g] = out
    # H4: take-over AUC (plan score predicts majority take-over)
    from sklearn.metrics import roc_auc_score

    res["takeover"] = {"n_plans": len(to), "rate": float(np.mean(list(to.values()))) if to else float("nan"), "auc": {}}
    if to and len(set(to.values())) == 2:
        for ev in evaluators:
            y, x = [], []
            for (sid, pid), t in to.items():
                v = key["scenes"][sid]["scores"][ev]["safety"][pid]
                y.append(t)
                x.append(-v if np.isfinite(v) else np.nan)
            ok = np.isfinite(x)
            res["takeover"]["auc"][ev] = float(roc_auc_score(np.array(y)[ok], np.array(x)[ok]))
    (OUT / f"results{tag}.json").write_text(json.dumps(res, indent=1))
    title = "# Experiment 1 results (pre-registered analysis)" + (" - single rater (amendment v4)" if args.single_rater else "")
    L = [title, "", f"Raters: {len(raters)}", ""]
    if args.interim:
        L += ["**Interim preview: unfinished sessions included. Not the reported result.**", ""]
    for r in res["raters"]:
        L.append(f"- {r['alias'] or r['rater']}: {r['n_answers']} answers; sessions "
                 + ", ".join(f"{s} {'ok' if v['valid'] else 'EXCLUDED'} (gold {v['gold_correct']} right / {v['gold_wrong']} wrong)" for s, v in r["sessions"].items()))
    L.append("")
    for g, o in res["goals"].items():
        L += [f"## {g}", "", f"labelled pairs {o['n_labelled']} / {o['n_pairs_rated']}, Krippendorff alpha {o['krippendorff_alpha']:.2f}, "
              f"noise ceiling {o['noise_ceiling']:.2f}", "",
              "| Evaluator | Acc (post-strat.) | 95% CI | decisive | R | D_safe | no CV | IE-covered | Kendall tau | planner pairs |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for ev, e in o["evaluators"].items():
            st = e["acc_by_stratum"]
            L.append(f"| {ev} | {e['acc_poststrat']:.3f} | [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}] | {e['decisive_rate']:.2f} | "
                     f"{st['R']:.2f} | {st['D_safe']:.2f} | {e['acc_without_cv']:.3f} | {e['acc_ie_covered']:.3f} | "
                     f"{e['kendall_tau']:.2f} | {e['planner_pair_acc']:.2f} |")
        h = o["ie_vs_pdms_disagreement"]
        L += ["", f"IE vs PDMS on disagreement pairs: IE right in {h['ie_right']}/{h['n']} (p = {h['p_hat']:.2f}, "
              f"95% CI [{h['ci95'][0]:.2f}, {h['ci95'][1]:.2f}], one-sided bootstrap p = {h['p_boot_one_sided']:.4f}, "
              f"binomial p = {h['p_binom_one_sided']:.4f})", ""]
        for k in [k for k in o if k.startswith(("h5_", "h6_"))]:
            h = o[k]
            L += [f"{h['hypothesis']} [{h['role']}] (sessions {h['sessions']}, {h['n_labelled_late']} labelled pairs): {h['evaluator']} vs PDMS where they disagree: "
                  f"{h['evaluator']} right in {h['right']}/{h['n']} (p = {h['p_hat']:.2f}, 95% CI [{h['ci95'][0]:.2f}, {h['ci95'][1]:.2f}], "
                  f"one-sided bootstrap p = {h['p_boot_one_sided']:.4f}, binomial p = {h['p_binom_one_sided']:.4f})", ""]
    L += ["## Take-over", "", f"plans with a majority vote: {res['takeover']['n_plans']}, take-over rate {res['takeover']['rate']:.2f}", ""]
    L += [f"- {ev}: AUC {a:.3f}" for ev, a in res["takeover"]["auc"].items()]
    (OUT / f"results{tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
