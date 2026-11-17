"""IE v4 Driving Competence: dominance verdicts and the weight-robust comparison."""

import numpy as np

from independent_examiner.stage8_scoring.competence import compare, dominance, rank

G = ("safety", "comfort", "efficiency")
rng = np.random.default_rng(0)


def _draws(means, sd=0.3, n=500):
    return {g: rng.normal(m, sd, n) for g, m in zip(G, means)}, dict(zip(G, means))


def test_dominance_rules():
    v = lambda *xs: {g: {"verdict": x} for g, x in zip(G, xs)}  # noqa: E731
    assert dominance(v("better", "tie", "tie")) == "A better"
    assert dominance(v("worse", "tie", "worse")) == "B better"
    assert dominance(v("tie", "tie", "tie")) == "equal"
    assert dominance(v("better", "worse", "tie")) == "trade-off"


def test_trade_off_is_not_an_improvement():
    # progress up, safety and comfort down: what PDMS can reward, competence must not call "better"
    d, p = _draws((-2.0, -5.0, +4.0))
    r = compare(p, d, G)
    assert r["verdict"] == "trade-off"
    assert 0.0 < r["win_share"] < 0.5


def test_clear_improvement_dominates():
    d, p = _draws((+2.0, +1.0, 0.0))
    r = compare(p, d, G)
    assert r["verdict"] == "A better" and r["win_share"] > 0.99


def test_rank_copeland():
    res = {("a", "b"): {"verdict": "A better", "p_a_better": 0.9}, ("a", "c"): {"verdict": "trade-off", "p_a_better": 0.6},
           ("b", "c"): {"verdict": "B better", "p_a_better": 0.2}}
    assert [r["planner"] for r in rank(["a", "b", "c"], res)] == ["a", "c", "b"]


def test_pdms_form_scene_score():
    from independent_examiner.stage8_scoring.competence import competence_scene_scores

    gs = {"safety": np.array([60.0, 60.0, 60.0, np.nan]), "comfort": np.array([30.0, 30.0, np.nan, np.nan]),
          "efficiency": np.array([90.0, 90.0, 90.0, np.nan])}
    c = competence_scene_scores(gs, np.array([0, 1, 0, 0]))
    assert c[0] == (5 * 90 + 5 * 60 + 2 * 30) / 12      # PDMS weights 5 / 5 / 2
    assert c[1] == 0.0                                   # collision gate (the NC analogue)
    assert c[2] == (5 * 90 + 5 * 60) / 10               # comfort undefined -> weights renormalised
    assert np.isnan(c[3])


def test_paired_goal_scores_same_goal_set():
    from independent_examiner.stage8_scoring.competence import competence_scene_scores, paired_goal_scores

    ga = {"safety": np.array([80.0]), "comfort": np.array([50.0]), "efficiency": np.array([np.nan])}
    gb = {"safety": np.array([80.0]), "comfort": np.array([50.0]), "efficiency": np.array([10.0])}
    pa, pb = paired_goal_scores(ga, gb)
    z = np.zeros(1)
    assert competence_scene_scores(pa, z)[0] == competence_scene_scores(pb, z)[0]  # efficiency only on B is ignored


def test_paired_items_same_metric_set():
    from independent_examiner.stage8_scoring.competence import paired_items

    ia = [{"metric": "m1", "family": "f", "values": np.array([0.9, 0.5])}, {"metric": "m2", "family": "f", "values": np.array([0.1, 0.4])}]
    ib = [{"metric": "m1", "family": "f", "values": np.array([np.nan, 0.6])}, {"metric": "m2", "family": "f", "values": np.array([0.2, 0.3])}]
    pa, pb = paired_items(ia, ib)
    assert np.isnan(pa[0]["values"][0]) and pa[1]["values"][0] == 0.1  # m1 dropped on scene 0 for BOTH plans
