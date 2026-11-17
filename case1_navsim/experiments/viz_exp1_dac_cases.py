"""
case1_navsim/experiments/viz_exp1_dac_cases.py

Exp 1 follow-up (exploratory, 2026-11-02): what do PDMS drivable-area (DAC) failures look like in the scenes where
the single rater disagreed with PDMS or IE? One BEV per scene: the drivable area (the metric cache's PDM drivable map,
as used by PDMS DAC), the 3 rated plans as executed by the official LQR + bicycle simulator, every plan's footprint
at its worst drivable-area sample, the logged human path, and agents at t = 0.

Per plan it prints PDMS terms (NC, DAC), IE v1 safety, the rater's verdicts, and graded road-departure quantities:
  margin_m      min over t, corners of the signed distance to the drivable-area boundary (+ inside), uncapped
  out_area_max  largest footprint area outside the drivable area at any sample [m^2]
  t_out_s       time with any footprint part outside [s]

Usage:
    PYTHONPATH=. python case1_navsim/experiments/viz_exp1_dac_cases.py <export_dir> [scene ...]
Output: L/exp1_dac_cases/<scene>.png, cases.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shapely  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.extract_rule_context import load_rule_context  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.frames import global_to_frame  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.scene_context import load_scene_context  # noqa: E402
from independent_examiner.stage4_evidence.metrics.common import ego_footprint_corners  # noqa: E402

G = RESULTS_ROOT / "goal_exam_full"
RC = RESULTS_ROOT / "goal_exam_full_v2" / "inputs" / "rule_context"
E1 = RESULTS_ROOT / "exp1_external_validity"
OUT = QUALITATIVE_ROOT / "exp1_dac_cases"
DEFAULT = ("e003", "e043", "e071", "e100", "e139", "e056", "e070", "e052", "e091", "e116")
COLORS = {"x": "#2a78d6", "y": "#eb6834", "z": "#1baf7a"}
BG, ROAD_C, AGENT_C, INK = "#fcfcfb", "#e2e2de", "#b9b9b4", "#0b0b0b"


def departure(states, area, dims):
    c = ego_footprint_corners(states[:, :3], dims)  # (T, 4, 2)
    flat = c.reshape(-1, 2)
    d = shapely.distance(area.boundary, shapely.points(flat))
    signed = np.where(shapely.contains_xy(area, flat[:, 0], flat[:, 1]), d, -d).reshape(len(c), 4)
    polys = shapely.polygons(c)
    out = shapely.area(shapely.difference(polys, area))
    t_worst = int(np.argmin(signed.min(1)))
    return {"margin_m": float(signed.min()), "out_area_max": float(out.max()), "t_out_s": float((out > 0.01).sum() * 0.1),
            "t_worst": t_worst, "corners": c}


def main():
    export = Path(sys.argv[1])
    scenes = sys.argv[2:] or DEFAULT
    key = json.load(open(E1 / "key.json"))
    ans = {}
    for f in export.glob("ratings/*/a/*.json"):
        d = json.load(open(f))
        d = d.get("data", d)
        ans[d["item"]] = d
    tr, pe = {}, {}
    OUT.mkdir(parents=True, exist_ok=True)
    L = ["# Exp 1: PDMS drivable-area failures in disputed scenes (exploratory)", "",
         "margin = min signed distance of the footprint to the drivable-area boundary (negative = outside); "
         "out area = largest footprint area outside; t out = time partly outside. Rater: safer pick per pair, take-over.", ""]
    for sid in scenes:
        s = key["scenes"][sid]
        tok = s["token"]
        rc = load_rule_context(RC / f"{tok}.npz")
        ctx = load_scene_context(G / "inputs" / "scene_context" / f"{tok}.npz")
        area, dims = rc["drivable"], ctx["ego_dims"]
        rows, paths = [], {}
        for pid, p in sorted(s["plans"].items()):
            for src in (p, "human"):
                if src not in tr:
                    with np.load(G / "inputs" / "trajectories" / f"{src}.npz") as d:
                        tr[src] = {"tokens": list(d["tokens"]), "sim": d["sim_states"]}
                    pe[src] = pd.read_csv(RESULTS_ROOT / "general_eval_full" / f"{src}" / "per_scene.csv").set_index("scene_token") \
                        if src != "human" else None
            st = tr[p]["sim"][tr[p]["tokens"].index(tok)]
            dep = departure(st, area, dims)
            paths[pid] = (st, dep)
            r = pe[p].loc[tok]
            to = [a["takeover"].get(pid) for k, a in ans.items() if k.startswith(sid + "_") and pid in a["takeover"]]
            rows.append({"pid": pid, "planner": p, "NC": r.no_collision, "DAC": r.drivable_area_compliance, "EP": r.ego_progress,
                         "pdms": r.pdms, "ie": s["scores"]["ie"]["safety"][pid], **{k: dep[k] for k in ("margin_m", "out_area_max", "t_out_s")},
                         "takeover": f"{sum(bool(t) for t in to)}/{len(to)}"})
        hum = tr["human"]["sim"][tr["human"]["tokens"].index(tok)]
        hdep = departure(hum, area, dims)
        origin = paths["x"][0][0, :3]

        def loc(xy):
            return global_to_frame(np.c_[xy, np.zeros(len(xy))], origin)[:, :2]

        fig, ax = plt.subplots(figsize=(9, 6.2), facecolor=BG)
        allp = np.concatenate([loc(v[0][:, :2]) for v in paths.values()] + [loc(hum[:, :2])])
        lo, hi = allp.min(0) - 10, allp.max(0) + 10
        span = max(hi - lo)
        mid = (lo + hi) / 2
        ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
        ax.set_ylim(mid[1] - span * 0.34, mid[1] + span * 0.34)
        ax.set_aspect("equal")
        ax.set_facecolor("#c9c9c4")
        for g in getattr(area, "geoms", [area]):
            xy = loc(np.asarray(g.exterior.coords))
            ax.fill(xy[:, 0], xy[:, 1], color=ROAD_C, ec="#9d9d98", lw=0.8, zorder=0)
            for hole in g.interiors:
                h = loc(np.asarray(hole.coords))
                ax.fill(h[:, 0], h[:, 1], color="#c9c9c4", ec="#9d9d98", lw=0.8, zorder=0)
        types = np.asarray(ctx["agent_types"]).astype(str)
        for a in range(len(types)):
            c0 = ctx["agent_corners"][a, 0]
            if types[a] in ("VEHICLE", "BICYCLE", "PEDESTRIAN") and not np.isnan(c0).any():
                cc = loc(c0)
                ax.fill(cc[:, 0], cc[:, 1], color=AGENT_C, ec="#7a7a76", lw=0.5, zorder=2)
        hp = loc(hum[:, :2])
        ax.plot(hp[:, 0], hp[:, 1], color=INK, lw=1.4, ls=(0, (3, 2)), zorder=4, label=f"human log (margin {hdep['margin_m']:+.2f} m)")
        for row in rows:
            st, dep = paths[row["pid"]]
            col = COLORS[row["pid"]]
            p = loc(st[:, :2])
            ax.plot(p[:, 0], p[:, 1], color=col, lw=2.4, zorder=5,
                    label=f"{row['pid']}: {row['planner']}  DAC {row['DAC']:.0f}  margin {row['margin_m']:+.2f} m  IE {row['ie']:.0f}")
            fc = loc(dep["corners"][dep["t_worst"]])
            ax.fill(fc[:, 0], fc[:, 1], color=col, alpha=0.35, ec=col, lw=1.2, zorder=6)
            fe = loc(dep["corners"][-1])
            ax.fill(fe[:, 0], fe[:, 1], color="none", ec=col, lw=1.0, ls=":", zorder=6)
        c0 = loc(ego_footprint_corners(paths["x"][0][:1, :3], dims)[0])
        ax.fill(c0[:, 0], c0[:, 1], color="white", ec=INK, lw=1.2, zorder=7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.9)
        ax.set_title(f"{sid} ({s['stratum']})  token {tok}  — filled box: footprint at worst drivable-area sample; dotted: at 4 s",
                     fontsize=8.5)
        fig.tight_layout()
        fig.savefig(OUT / f"{sid}.png", dpi=130, facecolor=BG)
        plt.close(fig)

        L += [f"## {sid} ({s['stratum']}), human margin {hdep['margin_m']:+.2f} m", "",
              "| plan | planner | NC | DAC | EP | PDMS | IE v1 | margin m | out area m² | t out s | rater take-over |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {r['pid']} | {r['planner']} | {r['NC']:.1f} | {r['DAC']:.0f} | {r['EP']:.2f} | {r['pdms']:.2f} | {r['ie']:.1f} | "
              f"{r['margin_m']:+.2f} | {r['out_area_max']:.2f} | {r['t_out_s']:.1f} | {r['takeover']} |" for r in rows]
        picks = []
        for ab in ("xy", "xz", "yz"):
            a = ans.get(f"{sid}_{ab}")
            if a:
                pk = a["safety_pick"]
                picks.append(f"{ab}: {s['plans'][pk] if pk in s['plans'] else pk}")
        L += ["", "Rater safer: " + "; ".join(picks), "", f"![{sid}]({sid}.png)", ""]
    (OUT / "cases.md").write_text("\n".join(L) + "\n")
    print("\n".join(l for l in L if not l.startswith("![")))


if __name__ == "__main__":
    main()
