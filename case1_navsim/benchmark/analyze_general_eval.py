"""
case1_navsim/benchmark/analyze_general_eval.py

Lightweight, purely descriptive analysis of the `general_eval` module's
output (case1_navsim/results/quantitative/general_eval/*/per_scene.csv). This script does NOT
import `navsim` -- it only reads the CSVs already produced by
`case1_navsim/benchmark/run_general_eval.py` -- so it can run in any Python environment
with pandas + matplotlib (it happens to run fine under the `navsim`
conda env too, since nuplan-devkit already depends on both).

Per project instruction: this script only DESCRIBES the conventional
NAVSIM v1 evaluation results (distributions, a component breakdown, and
paired per-scene comparisons). It does not label any difference a
"strength" or "weakness" -- that framing is reserved for the future
Stage II/III (goal_exam/weakness_exam) modules, which this script and
its output are kept independent from.

Input:
    case1_navsim/results/quantitative/general_eval/<planner>/per_scene.csv   (one per planner)

Output:
    case1_navsim/results/quantitative/general_eval/figures/pdms_distribution.png
    case1_navsim/results/quantitative/general_eval/figures/pdms_boxplot.png
    case1_navsim/results/quantitative/general_eval/figures/component_means.png
    case1_navsim/results/quantitative/general_eval/figures/pairwise_scatter.png
    case1_navsim/results/quantitative/general_eval/paired_comparison.csv

Usage:
    PYTHONPATH=. /home/ubuntu/miniconda3/envs/navsim/bin/python case1_navsim/benchmark/analyze_general_eval.py
    # or, to analyze the debug split instead:
    PYTHONPATH=. /home/ubuntu/miniconda3/envs/navsim/bin/python case1_navsim/benchmark/analyze_general_eval.py --split debug
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")  # headless: no display in this environment
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
import sys  # noqa: E402

sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT  # noqa: E402

# Canonical planner order/colors (colorblind-safe, Okabe-Ito palette),
# applied consistently across every figure. Unknown planner names (e.g.
# a future addition) fall back to a default matplotlib color cycle so
# the script never breaks, it just loses the fixed color mapping.
PLANNER_ORDER = ["constant_velocity", "ego_status_mlp", "transfuser"]
PLANNER_COLORS = {
    "constant_velocity": "#D55E00",  # vermillion
    "ego_status_mlp": "#0072B2",  # blue
    "transfuser": "#009E73",  # green
}
_FALLBACK_COLORS = ["#E69F00", "#CC79A7", "#F0E442", "#56B4E9"]

COMPONENT_COLUMNS = {
    "NC": "no_collision",
    "DAC": "drivable_area_compliance",
    "TTC": "time_to_collision",
    "EP": "ego_progress",
    "Comfort": "comfort",
}

# "Approximately tied": per-scene PDMS values within this absolute
# tolerance are counted as neither A>B nor A<B. PDMS is bounded in
# [0, 1]; 1e-3 is small relative to that range while still absorbing
# harmless floating-point noise -- documented here since the project
# instructions did not pin an exact value.
TIE_EPSILON = 1e-3


def order_planners(names: List[str]) -> List[str]:
    known = [n for n in PLANNER_ORDER if n in names]
    unknown = sorted(n for n in names if n not in PLANNER_ORDER)
    return known + unknown


def color_for(planner: str, fallback_index: int) -> str:
    if planner in PLANNER_COLORS:
        return PLANNER_COLORS[planner]
    return _FALLBACK_COLORS[fallback_index % len(_FALLBACK_COLORS)]


def load_per_scene(results_dir: Path) -> Dict[str, pd.DataFrame]:
    """Discover every `<planner>/per_scene.csv` under `results_dir` and
    load it. Planners are whatever subdirectories actually contain a
    per_scene.csv (so e.g. a `figures/` output directory is naturally
    skipped).
    """
    frames = {}
    for csv_path in sorted(results_dir.glob("*/per_scene.csv")):
        planner_name = csv_path.parent.name
        frames[planner_name] = pd.read_csv(csv_path)
    if not frames:
        raise FileNotFoundError(f"No */per_scene.csv found under {results_dir}")
    return frames


def plot_pdms_distribution(frames: Dict[str, pd.DataFrame], planners: List[str], out_path: Path) -> None:
    """Figure 1: PDMS distribution for each planner (small-multiple
    histograms, shared x/y axes for direct visual comparison).
    """
    fig, axes = plt.subplots(1, len(planners), figsize=(4.2 * len(planners), 3.6), sharey=True)
    if len(planners) == 1:
        axes = [axes]
    bins = np.linspace(0, 1, 21)

    for i, (ax, planner) in enumerate(zip(axes, planners)):
        values = frames[planner]["pdms"]
        color = color_for(planner, i)
        ax.hist(values, bins=bins, color=color, edgecolor="white", linewidth=0.5)
        ax.axvline(values.mean(), color="black", linestyle="-", linewidth=1.2, label=f"mean={values.mean():.3f}")
        ax.axvline(
            values.median(), color="black", linestyle="--", linewidth=1.2, label=f"median={values.median():.3f}"
        )
        ax.set_title(f"{planner}\n(n={len(values)})", fontsize=10)
        ax.set_xlabel("PDMS")
        ax.set_xlim(0, 1)
        ax.legend(fontsize=8, loc="upper left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Number of scenes")
    fig.suptitle("PDMS distribution per planner (conventional NAVSIM v1 PDM Score)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pdms_boxplot(frames: Dict[str, pd.DataFrame], planners: List[str], out_path: Path) -> None:
    """Figure 2: box plot of per-scene PDMS by planner, with individual
    scenes overlaid as a jittered strip plot for texture.
    """
    fig, ax = plt.subplots(figsize=(1.8 * len(planners) + 2, 4.5))
    data = [frames[p]["pdms"].values for p in planners]

    box = ax.boxplot(
        data,
        tick_labels=planners,
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 5},
        medianprops={"color": "black"},
        widths=0.55,
    )
    rng = np.random.default_rng(0)  # fixed seed: jitter is deterministic/reproducible across re-runs
    for i, (planner, values) in enumerate(zip(planners, data)):
        color = color_for(planner, i)
        box["boxes"][i].set_facecolor(color)
        box["boxes"][i].set_alpha(0.55)
        jitter_x = i + 1 + rng.uniform(-0.12, 0.12, size=len(values))
        ax.scatter(jitter_x, values, color=color, s=8, alpha=0.35, linewidths=0, zorder=3)

    ax.set_ylabel("PDMS")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Per-scene PDMS distribution by planner")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_component_means(frames: Dict[str, pd.DataFrame], planners: List[str], out_path: Path) -> None:
    """Figure 3: grouped bar chart of mean PDMS sub-components
    (NC, DAC, TTC, EP, Comfort) -- one group of bars per component, one
    bar per planner within each group.
    """
    components = list(COMPONENT_COLUMNS.keys())
    num_planners = len(planners)
    bar_width = 0.8 / num_planners
    x = np.arange(len(components))

    fig, ax = plt.subplots(figsize=(2.0 * len(components) + 1.5, 4.5))
    for i, planner in enumerate(planners):
        means = [frames[planner][col].mean() for col in COMPONENT_COLUMNS.values()]
        offset = (i - (num_planners - 1) / 2) * bar_width
        ax.bar(x + offset, means, width=bar_width, label=planner, color=color_for(planner, i))

    ax.set_xticks(x)
    ax.set_xticklabels(components)
    ax.set_ylabel("Mean value (official NAVSIM component)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Mean PDMS component values per planner", pad=38)
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=num_planners, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pairwise_scatter(frames: Dict[str, pd.DataFrame], planners: List[str], out_path: Path) -> None:
    """Figure 4: one scatter plot per planner pair, comparing per-scene
    PDMS on the identical (inner-joined) set of scene tokens.
    """
    pairs = list(itertools.combinations(planners, 2))
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.4 * len(pairs), 4.2))
    if len(pairs) == 1:
        axes = [axes]

    for ax, (a, b) in zip(axes, pairs):
        merged = frames[a][["scene_token", "pdms"]].merge(
            frames[b][["scene_token", "pdms"]], on="scene_token", suffixes=(f"_{a}", f"_{b}")
        )
        x, y = merged[f"pdms_{a}"], merged[f"pdms_{b}"]
        r = np.corrcoef(x, y)[0, 1] if len(merged) > 1 else float("nan")

        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, zorder=1)
        ax.scatter(x, y, s=14, alpha=0.5, color="#444444", zorder=2)
        ax.set_xlabel(f"{a} PDMS")
        ax.set_ylabel(f"{b} PDMS")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        ax.set_title(f"n={len(merged)}, r={r:.3f}", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Per-scene PDMS: pairwise comparison (identical scene tokens)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_paired_comparison(frames: Dict[str, pd.DataFrame], planners: List[str]) -> pd.DataFrame:
    """For every pair of planners, compute descriptive (NOT evaluative)
    paired statistics on their identical, inner-joined scene-token set:
    mean/median PDMS difference, the fraction of scenes where A>B, A<B,
    or the two are within `TIE_EPSILON` of each other, plus the Pearson
    correlation as an additional descriptive statistic.

    This function does not label either planner as "better"/"stronger" --
    it reports symmetric, literal counts. Interpretation is explicitly
    out of scope here (reserved for a future Stage II/III module).
    """
    rows = []
    for a, b in itertools.combinations(planners, 2):
        merged = frames[a][["scene_token", "pdms"]].merge(
            frames[b][["scene_token", "pdms"]], on="scene_token", suffixes=(f"_{a}", f"_{b}")
        )
        assert len(merged) == merged["scene_token"].nunique(), "Duplicate scene_token in paired comparison."

        diff = merged[f"pdms_{a}"] - merged[f"pdms_{b}"]
        n = len(merged)
        r = np.corrcoef(merged[f"pdms_{a}"], merged[f"pdms_{b}"])[0, 1] if n > 1 else float("nan")

        rows.append(
            {
                "planner_a": a,
                "planner_b": b,
                "n_common_scenes": n,
                "mean_pdms_diff_a_minus_b": diff.mean(),
                "median_pdms_diff_a_minus_b": diff.median(),
                "frac_a_gt_b": float((diff > TIE_EPSILON).mean()),
                "frac_a_lt_b": float((diff < -TIE_EPSILON).mean()),
                "frac_approximately_tied": float((diff.abs() <= TIE_EPSILON).mean()),
                "tie_epsilon": TIE_EPSILON,
                "pearson_r": r,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight, descriptive analysis of general_eval results.")
    parser.add_argument(
        "--split",
        default="navtest",
        choices=["navtest", "debug", "navtest_full"],
        help="Which general_eval output to analyze: 'navtest' (case1_navsim/results/quantitative/general_eval/, default), "
        "'debug' (case1_navsim/results/quantitative/general_eval_debug/) or 'navtest_full' (case1_navsim/results/quantitative/general_eval_full/).",
    )
    args = parser.parse_args()

    results_subdir = {"navtest": "general_eval", "debug": "general_eval_debug", "navtest_full": "general_eval_full"}
    results_dir = RESULTS_ROOT / results_subdir[args.split]
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    frames = load_per_scene(results_dir)
    planners = order_planners(list(frames.keys()))
    print(f"Loaded per_scene.csv for {len(planners)} planner(s) from {results_dir}: {planners}")

    plot_pdms_distribution(frames, planners, figures_dir / "pdms_distribution.png")
    print(f"Saved: {figures_dir / 'pdms_distribution.png'}")

    plot_pdms_boxplot(frames, planners, figures_dir / "pdms_boxplot.png")
    print(f"Saved: {figures_dir / 'pdms_boxplot.png'}")

    plot_component_means(frames, planners, figures_dir / "component_means.png")
    print(f"Saved: {figures_dir / 'component_means.png'}")

    if len(planners) >= 2:
        plot_pairwise_scatter(frames, planners, figures_dir / "pairwise_scatter.png")
        print(f"Saved: {figures_dir / 'pairwise_scatter.png'}")

        paired_df = compute_paired_comparison(frames, planners)
        paired_path = results_dir / "paired_comparison.csv"
        paired_df.to_csv(paired_path, index=False)
        print(f"Saved: {paired_path}")
        print(paired_df.to_string(index=False))
    else:
        print("Only one planner found; skipping pairwise scatter plot and paired_comparison.csv.")


if __name__ == "__main__":
    main()
