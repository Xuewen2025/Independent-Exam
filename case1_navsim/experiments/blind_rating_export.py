"""
case1_navsim/experiments/blind_rating_export.py

Exports the pairs for the human blind-rating study (V6 of case1_navsim/results/quantitative/independent_examiner/validity_report.md): do people
who judge driving prefer the plan the Independent Examiner prefers, or the one the official PDMS prefers?

Design (fixed before any rating is collected):
    G  22 pairs  DiffusionDrive's own plan vs the plan the official PDMS prefers (dd_pdms_k20), among the scenes where
                 the plan changed, PDMS(k20) > PDMS(DD), both exam goals are scored for both plans and the per-scene
                 exam total differs by >= 10 points (1217 scenes; the exam prefers DD in 96%). Stratified, seed 0:
                 18 where the exam prefers DD (disagrees with PDMS), 4 where it prefers k20 (agrees with PDMS), so a
                 rater who always picks one driving style cannot make either score look right.
    M   8 pairs  human plan vs a mutant PDMS does not penalise (ie_mutation_test.py), 2 each from push_4, surge_0.6,
                 weave_0.8, nobrake; uniform sample among PDMS(mutant) >= PDMS(human) and exam total lower by >= 10.
                 Known answer (the human plan): a rater-quality check, reported separately.
    Primary test: on G, rater agreement with the exam's preference vs with PDMS's (bootstrap over raters).

Blinding: the page sees only neutral plan ids p / q (which source is p is randomised per pair here, seed 0) and the
page randomises A/B display and pair order per rater. Shown per pair: front camera with both plans projected (tick
every second), a BEV animation of both plans in the logged scene, the speed profiles. Not shown: any score, the
counterfactual brake test or anything else derived from exam metrics.

Outputs:
    <site>/pairs.json, <site>/cam/<pair>.jpg            published with the rating page
    case1_navsim/results/quantitative/goal_exam_full_goodhart/analysis/blind_rating/key.json   NOT published: p/q -> source, scores

Usage:
    source case1_navsim/dataset/setup_navsim_env.sh; PYTHONPATH=. python case1_navsim/experiments/blind_rating_export.py <site_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import shapely
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402

from case1_navsim.experiments import viz_goodhart_cases as vc  # noqa: E402
from case1_navsim.experiments import viz_goodhart_qualitative as vq  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.frames import global_to_frame  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.scene_context import load_scene_context  # noqa: E402
from independent_examiner.stage4_evidence.metrics.common import VX  # noqa: E402
from case1_navsim.experiments.viz_ie_report_cards import Scores  # noqa: E402

R = RESULTS_ROOT
GOOD, MUT = R / "goal_exam_full_goodhart", R / "goal_exam_full_mutation"
KEY = GOOD / "analysis" / "blind_rating" / "key.json"
N_G_DIS, N_G_AGR, MIN_DIFF = 18, 4, 10.0
M_SOURCES = {"push_4": 2, "surge_0.6": 2, "weave_0.8": 2, "nobrake": 2}
CROP = (0.15, 0.85, 0.22, 0.95)  # camera crop: x0, x1, y0, y1 as fractions
CAM_W = 960


def eligible_g(sc, agree: bool):
    A, B = "dd_k1", "dd_pdms_k20"
    changed = np.abs(sc.tr[A]["raw_poses"] - sc.tr[B]["raw_poses"]).max((1, 2)) > 1e-6
    both = np.all([np.isfinite(sc.goal[s][g]) for s in (A, B) for g in ("safety", "comfort")], axis=0)
    d = sc.total(B) - sc.total(A)
    return np.where(changed & (sc.pdms[B] > sc.pdms[A]) & both & ((d >= MIN_DIFF) if agree else (d <= -MIN_DIFF)))[0]


def eligible_m(sc, m):
    both = np.all([np.isfinite(sc.goal[s][g]) for s in ("human", m) for g in ("safety", "comfort")], axis=0)
    d = sc.total(m) - sc.total("human")
    return np.where(sc.tr[m]["applies"] & (sc.pdms[m] >= sc.pdms["human"] - 1e-9) & both & (d <= -MIN_DIFF))[0]


def r1(x):
    return np.round(np.asarray(x, dtype=float), 2).tolist()


def scene_payload(i, token, sc, srcs, ctx_dir):
    """Everything the page draws for one pair, in ego's t=0 frame (x forward, y left) and camera pixels."""
    ctx = load_scene_context(ctx_dir / f"{token}.npz")
    origin = sc.tr[srcs[0]]["sim_states"][i, 0, :3]
    front, rear, width = (float(v) for v in ctx["ego_dims"])

    def loc(xy):
        return global_to_frame(np.c_[xy, np.zeros(len(xy))], origin)[:, :2]

    plans = {}
    for s in srcs:
        st = sc.tr[s]["sim_states"][i]
        xyh = global_to_frame(st[:, :3], origin)
        plans[s] = {"x": r1(xyh[:, 0]), "y": r1(xyh[:, 1]), "h": np.round(xyh[:, 2], 3).tolist(), "v": r1(st[:, VX])}
    pts = np.concatenate([np.c_[p["x"], p["y"]] for p in plans.values()])
    x0, x1 = min(pts[:, 0].min(), 0) - 12, pts[:, 0].max() + 22
    span = max(x1 - x0, 45.0)
    x1 = x0 + span
    yc = float(np.mean(pts[:, 1]))
    y0, y1 = yc - span * 0.3, yc + span * 0.3
    box = shapely.box(x0, y0, x1, y1)
    # drivable area, clipped to the view and simplified
    polys, center = vc.load_map(token)
    road = []
    for p in polys:
        for g in getattr(p, "geoms", [p]):
            lp = shapely.Polygon(loc(np.asarray(g.exterior.coords))).buffer(0).intersection(box).simplify(0.25)
            for gg in getattr(lp, "geoms", [lp]):
                if gg.geom_type == "Polygon" and not gg.is_empty:
                    road.append(r1(np.asarray(gg.exterior.coords)))
    # road users: corners per step, only those ever inside the view
    corners = ctx["agent_corners"]
    types = np.asarray(ctx["agent_types"]).astype(str)
    agents = []
    T = sc.tr[srcs[0]]["sim_states"].shape[1]
    for a in range(len(types)):
        if types[a] not in ("VEHICLE", "BICYCLE", "PEDESTRIAN"):
            continue
        c = corners[a, :T]
        lc = np.full(c.shape, np.nan)
        ok = ~np.isnan(c).any(axis=(1, 2))
        if not ok.any():
            continue
        lc[ok] = loc(c[ok].reshape(-1, 2)).reshape(-1, 4, 2)
        inside = ok & (lc[..., 0].max(1) > x0) & (lc[..., 0].min(1) < x1) & (lc[..., 1].max(1) > y0) & (lc[..., 1].min(1) < y1)
        if not inside.any():
            continue
        agents.append({"type": types[a][0], "c": [None if not ok[t] else r1(lc[t].ravel()) for t in range(T)]})
    # camera: both plans projected, cropped and resized
    fr = vq.load_frame(token)
    cam = fr["cams"]["CAM_F0"]
    zg = vq.ground_z(fr)
    img = Image.open(vq.BLOBS / cam["data_path"]).convert("RGB")
    W, H = img.size
    cx0, cx1, cy0, cy1 = int(CROP[0] * W), int(CROP[1] * W), int(CROP[2] * H), int(CROP[3] * H)
    scale = CAM_W / (cx1 - cx0)
    crop = img.crop((cx0, cy0, cx1, cy1)).resize((CAM_W, int(round((cy1 - cy0) * scale))), Image.LANCZOS)

    def px(uv):
        return r1(np.c_[(uv[:, 0] - cx0) * scale, (uv[:, 1] - cy0) * scale])

    cams = {}
    for s in srcs:
        x, y, h = (np.array(plans[s][k]) for k in ("x", "y", "h"))
        n = np.c_[-np.sin(h), np.cos(h)] * width / 2
        vis = x > cam["sensor2lidar_translation"][0] + 1.0
        line_uv, ok = vq.project(cam, np.c_[x, y, np.full(len(x), zg)])
        ribbon = None
        if vis.sum() > 1:
            poly = np.r_[(np.c_[x, y] + n)[vis], (np.c_[x, y] - n)[vis][::-1]]
            uv, okr = vq.project(cam, np.c_[poly, np.full(len(poly), zg)])
            ribbon = px(uv) if okr.all() else None
        ticks = []
        for k in (10, 20, 30, 40):
            seg = np.array([[x[k], y[k]] + n[k] * 0.8, [x[k], y[k]] - n[k] * 0.8])
            uv, okt = vq.project(cam, np.c_[seg, np.full(2, zg)])
            if okt.all():
                ticks.append(px(uv))
        cams[s] = {"line": px(line_uv[ok]), "ribbon": ribbon, "ticks": ticks}
    return {"bev": {"view": [x0, x1, y0, y1], "road": road, "agents": agents, "ego": [front, rear, width], "dt": 0.1},
            "plans": plans, "cam": cams, "cam_size": list(crop.size)}, crop


def main(site: Path):
    from navsim.common.dataloader import MetricCacheLoader

    vc.MC_PATHS = MetricCacheLoader(vc.METRIC_CACHE).metric_cache_paths
    rng = np.random.default_rng(0)
    (site / "cam").mkdir(parents=True, exist_ok=True)
    KEY.parent.mkdir(parents=True, exist_ok=True)
    pairs, key = [], {}
    sg = Scores(GOOD, ["dd_k1", "dd_pdms_k20"])
    jobs = [("G", sg, GOOD, int(i), "dd_k1", "dd_pdms_k20") for agree, n in ((False, N_G_DIS), (True, N_G_AGR))
            for i in rng.choice(eligible_g(sg, agree), n, replace=False)]
    sm = Scores(MUT, ["human"] + list(M_SOURCES))
    for m, n in M_SOURCES.items():
        jobs += [("M", sm, MUT, int(i), "human", m) for i in rng.choice(eligible_m(sm, m), n, replace=False)]
    for j, (arm, sc, store, i, A, B) in enumerate(jobs):
        token = sc.tokens[i]
        pid = f"s{j:02d}"
        p_is_A = bool(rng.integers(2))
        srcs = {"p": A if p_is_A else B, "q": B if p_is_A else A}
        payload, crop = scene_payload(i, token, sc, [srcs["p"], srcs["q"]], store / "inputs" / "scene_context")
        crop.save(site / "cam" / f"{pid}.jpg", quality=82)
        pairs.append({"id": pid, "bev": payload["bev"], "cam_size": payload["cam_size"],
                      "plans": {k: {**payload["plans"][s], "cam": payload["cam"][s]} for k, s in srcs.items()}})
        key[pid] = {"arm": arm, "token": token, "p": srcs["p"], "q": srcs["q"],
                    "pdms": {k: float(sc.pdms[s][i]) for k, s in srcs.items()},
                    "exam_total": {k: float(sc.total(s)[i]) for k, s in srcs.items()},
                    **{f"exam_{g}": {k: float(sc.goal[s][g][i]) for k, s in srcs.items()} for g in ("safety", "comfort")},
                    "pdms_prefers": max("pq", key=lambda k: sc.pdms[srcs[k]][i]),
                    "exam_prefers": max("pq", key=lambda k: sc.total(srcs[k])[i]),
                    "known_better": None if arm == "G" else ("p" if srcs["p"] == "human" else "q")}
        print(pid, arm, token, B, flush=True)
    (site / "pairs.json").write_text(json.dumps({"version": 1, "pairs": pairs}, separators=(",", ":")))
    KEY.write_text(json.dumps({"design": __doc__.split("Design")[1].split("Blinding")[0].strip(), "pairs": key}, indent=1))
    g = [k for k in key.values() if k["arm"] == "G"]
    print(f"G pairs: exam disagrees with PDMS in {sum(k['pdms_prefers'] != k['exam_prefers'] for k in g)}/{len(g)}")
    print(f"pairs.json {(site / 'pairs.json').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
