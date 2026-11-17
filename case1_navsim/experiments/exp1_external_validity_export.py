"""
case1_navsim/experiments/exp1_external_validity_export.py

Experiment 1 (external validity): exports the scenes for the human pairwise study and the per-scene scores of every
compared evaluator. Pre-registration: case1_navsim/results/quantitative/exp1_external_validity/PREREGISTRATION.md
(everything below is fixed there before any rating is collected).

Evaluators, per scene and planner (higher = better):
    pdms            official PDMS
    pdms_terms      safety: NC x DAC x TTC        comfort: PDMS comfort term
    ade             - ADE of the raw plan (8 poses) to the logged human plan
    fixed_classic   mean frozen GLOBAL percentile of   safety: ttc_min, min_clearance, ego_evasive_severity
                                                       comfort: lon_jerk_rms, lat_jerk_rms, lat_accel_rms
                    (no decontamination, redundancy, coverage or scenario assignment; main text)
    fixed_allbank   same, all bank metrics of the goal with a calibration entry (appendix; reused by experiment 5)
    ie              frozen exam navtest_full_common v1, scene-level (viz_ie_report_cards.Scores); NaN = abstains

Scenes: evaluation side of navtest_full_logsplit_v2, the 8 planners, 3 plans per scene (3 pairs). A pair is
perceptible when the executed trajectories differ by >= 1 m at some step or by >= 1 m/s in speed at some step
(evaluator-free).
Plan sets (v2, 2026-10-28, before any rating): 2 learned planners drawn uniformly + 1 more drawn uniformly from the
remaining 6 (constant_velocity is the only non-learned one). Among a scene's eligible triads, one is drawn with that
generating probability: a triad with constant_velocity has 1/3 the weight of a triad of 3 learned planners. (v1 drew
triads uniformly; constant_velocity, the easiest to tell apart, was in 44% of pairs.)
Strata (disjoint scenes, seed 0, drawn in this order):
    R       50 scenes uniform among scenes with a perceptible triad; triad drawn as below
    D_safe  100 scenes with a perceptible triad containing a pair where IE safety and PDMS strictly disagree in sign
    (v1/v2 also had D_comf, 50 scenes chosen on comfort disagreement; merged into D_safe in v3 when the study was
    narrowed to safety)
Gold pairs (rater check, known answer = the human plan): 30 human-vs-mutant pairs from the mutation test, chosen
WITHOUT any exam or PDMS score (only "mutant applies"; the defect is visible by construction): push_4 15, nobrake 15
(safety question; v3, after the comfort question was dropped -- v1/v2 also had surge_0.6 / weave_0.8 for comfort). Scenes of the V6 study are excluded everywhere.

Outputs:
    <site>/scenes.json, <site>/cam/<scene>.jpg                            published with the rating page
    Q/exp1_external_validity/key.json                                    NOT published: plan id -> planner, scores
    Q/exp1_external_validity/scene_scores.npz                            every evaluator x planner x evaluation scene

Usage:
    source case1_navsim/dataset/setup_navsim_env.sh; PYTHONPATH=. python case1_navsim/experiments/exp1_external_validity_export.py <site_dir>
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT  # noqa: E402

from case1_navsim.experiments import blind_rating_export as br  # noqa: E402
from case1_navsim.experiments import viz_goodhart_cases as vc  # noqa: E402
from case1_navsim.experiments.viz_ie_report_cards import CALIBRATION, Scores  # noqa: E402
from independent_examiner.registry import split_tokens  # noqa: E402
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage4_evidence.metrics.common import VX  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402

R = RESULTS_ROOT
MAIN, MUT = R / "goal_exam_full", R / "goal_exam_full_mutation"
OUT = R / "exp1_external_validity"
PLANNERS = ("constant_velocity", "ego_status_mlp", "transfuser", "ltf", "diffusiondrive", "diffusiondrive_v2",
            "recogdrive_il", "recogdrive_rl")
GOALS = ("safety", "comfort")
CLASSIC = {"safety": ("ttc_min", "min_clearance", "ego_evasive_severity"),
           "comfort": ("lon_jerk_rms", "lat_jerk_rms", "lat_accel_rms")}
# v3 (2026-10-28, safety only): the comfort-disagreement stratum is merged into D_safe
STRATA = (("R", None, 50), ("D_safe", "safety", 100))
MIN_DIST_M, MIN_DV_MPS = 1.0, 1.0
GOLD = {"push_4": ("safety", 15), "nobrake": ("safety", 15)}  # v3: safety question only


# ----------------------------------------------------------------------------------- evaluators
def fixed_exam(store: EvidenceStore, calib: FrozenCalibration, source: str, metrics) -> np.ndarray:
    """100 x mean over metrics of the frozen GLOBAL percentile (1 = better); NaN only where no metric is defined."""
    vals = store.values(source)
    cols = []
    for m in metrics:
        v = vals[m]
        p = np.full(len(v), np.nan)
        ok = np.isfinite(v)
        p[ok], _ = calib.normalize(m, None, v[ok])
        cols.append(p)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        return 100 * np.nanmean(np.stack(cols), axis=0)


def all_bank(calib: FrozenCalibration, goal: str):
    return tuple(m for m, e in calib.data["metrics"].items() if e["goal"] == goal)


def scene_scores():
    """{evaluator: {goal: (P, S) array}} on the evaluation scenes, plus tokens and the Scores object."""
    sc = Scores(MAIN, list(PLANNERS) + ["human"])
    ev_tokens = set(split_tokens("navtest_full_logsplit_v2", "evaluation", sc.tokens))
    keep = np.array([t in ev_tokens for t in sc.tokens])
    store = EvidenceStore(MAIN, tokens=sc.tokens)
    calib = FrozenCalibration.load(CALIBRATION)
    gen = {p: pd.read_csv(R / "general_eval_full" / p / "per_scene.csv").set_index("scene_token").loc[sc.tokens] for p in PLANNERS}
    human_raw = sc.tr["human"]["raw_poses"][:, :, :2]
    out = {e: {g: [] for g in GOALS} for e in ("pdms", "pdms_terms", "ade", "fixed_classic", "fixed_allbank", "ie")}
    for p in PLANNERS:
        g = gen[p]
        assert np.allclose(g["pdms"].values * 100, sc.pdms[p])
        terms = {"safety": 100 * g["no_collision"].values * g["drivable_area_compliance"].values * g["time_to_collision"].values,
                 "comfort": 100 * g["comfort"].values}
        ade = -np.linalg.norm(sc.tr[p]["raw_poses"][:, :, :2] - human_raw, axis=-1).mean(1)
        for goal in GOALS:
            out["pdms"][goal].append(sc.pdms[p])
            out["pdms_terms"][goal].append(terms[goal])
            out["ade"][goal].append(ade)
            out["fixed_classic"][goal].append(fixed_exam(store, calib, p, CLASSIC[goal]))
            out["fixed_allbank"][goal].append(fixed_exam(store, calib, p, all_bank(calib, goal)))
            out["ie"][goal].append(sc.goal[p][goal])
    scores = {e: {g: np.stack(v)[:, keep] for g, v in d.items()} for e, d in out.items()}
    return scores, [t for t, k in zip(sc.tokens, keep) if k], sc, np.where(keep)[0]


# ----------------------------------------------------------------------------------- selection
def perceptible(st_a: np.ndarray, st_b: np.ndarray) -> np.ndarray:
    """(S,) executed trajectories differ by >= 1 m, or by >= 1 m/s in speed, at some step."""
    d = np.linalg.norm(st_a[:, :, :2] - st_b[:, :, :2], axis=-1).max(1)
    return (d >= MIN_DIST_M) | (np.abs(st_a[:, :, VX] - st_b[:, :, VX]).max(1) >= MIN_DV_MPS)


def disagree(scores, goal: str, a: int, b: int) -> np.ndarray:
    """(S,) IE (goal) and full PDMS strictly prefer different plans."""
    di = scores["ie"][goal][a] - scores["ie"][goal][b]
    dp = scores["pdms"][goal][a] - scores["pdms"][goal][b]
    return np.isfinite(di) & (np.sign(di) * np.sign(dp) < 0)


def main(site: Path):
    from navsim.common.dataloader import MetricCacheLoader

    vc.MC_PATHS = MetricCacheLoader(vc.METRIC_CACHE).metric_cache_paths
    OUT.mkdir(parents=True, exist_ok=True)
    (site / "cam").mkdir(parents=True, exist_ok=True)
    scores, tokens, sc, idx = scene_scores()
    S, P = len(tokens), len(PLANNERS)
    np.savez_compressed(OUT / "scene_scores.npz", tokens=np.array(tokens), planners=np.array(PLANNERS),
                        **{f"{e}__{g}": a for e, d in scores.items() for g, a in d.items()})
    st = np.stack([sc.tr[p]["sim_states"][idx] for p in PLANNERS])  # (P, S, T, 11)
    pairs = list(itertools.combinations(range(P), 2))
    perc = {ab: perceptible(st[ab[0]], st[ab[1]]) for ab in pairs}
    dis = {g: {ab: disagree(scores, g, *ab) for ab in pairs} for g in GOALS}
    triads = list(itertools.combinations(range(P), 3))
    cv = PLANNERS.index("constant_velocity")
    tri_w = np.array([1.0 if cv in t else 3.0 for t in triads])  # generating probability of "2 learned + 1 any"

    def tri_pairs(t):
        return [(t[0], t[1]), (t[0], t[2]), (t[1], t[2])]

    ok_tri = np.stack([np.all([perc[ab] for ab in tri_pairs(t)], axis=0) for t in triads], axis=1)  # (S, n_triads)
    dis_tri = {g: np.stack([np.any([dis[g][ab] for ab in tri_pairs(t)], axis=0) for t in triads], axis=1) for g in GOALS}
    v6 = {k["token"] for k in json.load(open(br.KEY))["pairs"].values()}
    used = np.array([t in v6 for t in tokens])

    # population cells for post-stratification: all perceptible planner pairs on scenes with a perceptible triad
    has_tri = ok_tri.any(1) & ~used
    cells = {}
    for ab in pairs:
        m = perc[ab] & has_tri
        for s_d in (0, 1):
            for c_d in (0, 1):
                k = f"safe{s_d}_comf{c_d}"
                cells[k] = cells.get(k, 0) + int((m & (dis["safety"][ab] == s_d) & (dis["comfort"][ab] == c_d)).sum())
    n_pop = sum(cells.values())

    rng = np.random.default_rng(0)
    chosen = []  # (stratum, scene index, triad)
    for stratum, cond, n_s in STRATA:
        elig_tri = ok_tri if cond is None else ok_tri & dis_tri[cond]
        taken = {s for _, s, _ in chosen}
        cand = [s for s in np.where(elig_tri.any(1) & ~used)[0] if s not in taken]
        for s in rng.choice(cand, n_s, replace=False):
            ok = np.where(elig_tri[s])[0]
            t = triads[rng.choice(ok, p=tri_w[ok] / tri_w[ok].sum())]
            chosen.append((stratum, int(s), t))
        print(f"{stratum}: {len(cand)} eligible scenes", flush=True)

    # gold: human vs mutant, chosen without any score
    gold_jobs = []
    msc = {}
    with np.load(MUT / "inputs" / "trajectories" / "human.npz") as z:
        mtok = [str(t) for t in z["tokens"]]
        mh = z["sim_states"]
    taken_tok = {tokens[s] for _, s, _ in chosen} | v6
    for m, (goal, n) in GOLD.items():
        with np.load(MUT / "inputs" / "trajectories" / f"{m}.npz") as z:
            assert [str(t) for t in z["tokens"]] == mtok
            msc[m] = z["sim_states"]
            ok = z["applies"] & np.array([t not in taken_tok for t in mtok])
        for i in rng.choice(np.where(ok)[0], n, replace=False):
            gold_jobs.append((m, goal, int(i)))
            taken_tok.add(mtok[i])

    # payloads; plan ids are neutral and shuffled per scene
    scenes_out, key = [], {"scenes": {}, "gold": {}}

    class _Tr:  # adapter so blind_rating_export.scene_payload can read arbitrary plan sets
        def __init__(self, tr):
            self.tr = tr

    for j, (stratum, s, t) in enumerate(chosen):
        sid = f"e{j:03d}"
        names = [PLANNERS[k] for k in t]
        perm = rng.permutation(3)
        ids = {"xyz"[r]: names[perm[r]] for r in range(3)}
        tr = {pid: {"sim_states": st[PLANNERS.index(n)][[s]]} for pid, n in ids.items()}
        payload, crop = br.scene_payload(0, tokens[s], _Tr(tr), list(ids), MAIN / "inputs" / "scene_context")
        crop.save(site / "cam" / f"{sid}.jpg", quality=80)
        scenes_out.append({"id": sid, "kind": "study", "bev": payload["bev"], "cam_size": payload["cam_size"],
                           "plans": {k: {**payload["plans"][k], "cam": payload["cam"][k]} for k in ids},
                           "pairs": [["x", "y"], ["x", "z"], ["y", "z"]]})
        pi = {pid: PLANNERS.index(n) for pid, n in ids.items()}
        key["scenes"][sid] = {"stratum": stratum, "token": tokens[s], "plans": ids,
                              "scores": {e: {g: {pid: float(scores[e][g][k][s]) for pid, k in pi.items()} for g in GOALS}
                                         for e in scores},
                              "pair_cells": {f"{a}{b}": {"safety_disagree": bool(dis["safety"][tuple(sorted((pi[a], pi[b])))][s]),
                                                         "comfort_disagree": bool(dis["comfort"][tuple(sorted((pi[a], pi[b])))][s])}
                                             for a, b in (("x", "y"), ("x", "z"), ("y", "z"))}}
        print(sid, stratum, tokens[s], names, flush=True)
    for j, (m, goal, i) in enumerate(gold_jobs):
        gid = f"g{j:02d}"
        human_is_x = bool(rng.integers(2))
        ids = {"x": "human", "y": m} if human_is_x else {"x": m, "y": "human"}
        tr = {pid: {"sim_states": (mh if n == "human" else msc[m])[[i]]} for pid, n in ids.items()}
        payload, crop = br.scene_payload(0, mtok[i], _Tr(tr), ["x", "y"], MAIN / "inputs" / "scene_context")
        crop.save(site / "cam" / f"{gid}.jpg", quality=80)
        scenes_out.append({"id": gid, "kind": "gold", "bev": payload["bev"], "cam_size": payload["cam_size"],
                           "plans": {k: {**payload["plans"][k], "cam": payload["cam"][k]} for k in ids},
                           "pairs": [["x", "y"]]})
        key["gold"][gid] = {"token": mtok[i], "mutant": m, "question": goal, "plans": ids,
                            "known_better": "x" if human_is_x else "y"}
        print(gid, m, mtok[i], flush=True)

    (site / "scenes.json").write_text(json.dumps({"version": 1, "scenes": scenes_out}, separators=(",", ":")))
    key["population_cells"] = {"n_pairs": n_pop, "counts": cells}
    key["design"] = __doc__.split("Evaluators")[1].split("Outputs")[0].strip()
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    print(f"population pairs {n_pop}: {cells}")
    print(f"scenes.json {(site / 'scenes.json').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
