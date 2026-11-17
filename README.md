# evaluation

Code, data pointers and results for the paper on metric overfitting in driving planners: gains on the metric a
planner was optimized for do not reliably indicate gains in capability, and the **Independent Examiner (IE)** checks
them with goal-specific exams the planner never saw during training.

```
paper/                  IROS manuscript (paper/iros/root.tex), related-work notes, idea notes
independent_examiner/   the IE module: the whole pipeline, stage 1 -> stage 9 (benchmark-agnostic)
case1_navsim/           case study 1: NAVSIM v1.1 navtest
  dataset/              where the data lives (outside the repo) + download / caching / split scripts
  planners/             8 planner adapters, vendored model code, checkpoint registry, training cards
  benchmark/            official PDM Score (PDMS) evaluation, the score the planners were optimized for
  experiments/          Goodhart best-of-k, mutation test, parameter sweep, blind rating, figures, run drivers
  results/              quantitative/ (scores, evidence, exams, reports) and qualitative/ (figures, report cards)
other/                  requirements, legacy README, list of what was removed in the 2026-10-27 clean-up
```

Start with `independent_examiner/README.md` for the pipeline and `case1_navsim/README.md` for reproducing the case
study. The validity evidence (V1-V6) is summarized in
`case1_navsim/results/quantitative/independent_examiner/validity_report.md`.

## Environment

Everything runs from the repo root with `PYTHONPATH=.`:

```bash
source case1_navsim/dataset/setup_navsim_env.sh          # NAVSIM env vars (data, maps, devkit)
PY=/home/ubuntu/miniconda3/envs/navsim/bin/python        # conda env `navsim` (Python 3.9)
PYTHONPATH=. $PY -m pytest -q independent_examiner/tests  # 34 tests
```

ReCogDrive needs the `recogdrive` conda env (`navsim` clone + transformers 4.37.2); see `case1_navsim/planners/README.md`.
