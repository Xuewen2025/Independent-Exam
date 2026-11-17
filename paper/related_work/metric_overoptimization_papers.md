# Related work: gains on the training metric ≠ gains in capability

Search date: 2026-10-25. Purpose: Related Work / Introduction support for the thesis
"Gains on the metric a planner was trained on do not reliably indicate gains in capability; whether an improvement is
real can only be checked with independent metrics the planner never saw during training."
Queries used only public keywords (paper titles, author names, topic terms). Status: `verified` = venue/claim checked
on a primary or proceedings page; `check` = exists, but the specific claim/quote must be read in the full text before citing.

## A. Goodhart's law: origin and formalization

| Paper | Venue | Type | Status | How to use it |
|---|---|---|---|---|
| Goodhart, "Problems of Monetary Management: The U.K. Experience" (1975) | RBA *Papers in Monetary Economics* vol. 1 | other | check (quote via secondary sources) | Origin: "any observed statistical regularity will tend to collapse once pressure is placed upon it for control purposes." |
| Strathern, "'Improving ratings': audit in the British University system" | *European Review* 5(3):305–321, 1997 | other | check (quote location) | Source of the popular form "When a measure becomes a target, it ceases to be a good measure." |
| Campbell, "Assessing the impact of planned social change" | *Evaluation and Program Planning* 2(1):67–90, 1979 | other | verified (venue) | Campbell's law: the more an indicator is used for decisions, the more it is subject to corruption pressures. |
| Manheim & Garrabrant, "Categorizing Variants of Goodhart's Law" | arXiv 1803.04585, 2018 | theory | verified | Four variants (regressional, extremal, causal, adversarial). Our oracle best-of-k is *regressional/extremal* Goodhart; use the taxonomy to name the mechanism. |
| Hennessy & Goodhart, "Goodhart's Law and Machine Learning: A Structural Perspective" | *Int. Economic Review* 64(3):1075–1086, 2023 | theory | verified | Formal ML treatment; LBS abstract: standard cross-validation fails to detect Goodhart bias — i.e. held-out data from the *same metric* does not catch it. |
| Thomas & Uminsky, "Reliance on metrics is a fundamental challenge for AI" | *Patterns* 3(5):100476, 2022 | survey/position | verified | Recommends a *slate of metrics* + external audits — the same remedy as our independent exam. |

## B. Reward hacking / proxy over-optimization (closest methodological analogue)

| Paper | Venue | Type | Status | How to use it |
|---|---|---|---|---|
| Gao, Schulman, Hilton, "Scaling Laws for Reward Model Overoptimization" | ICML 2023 (PMLR 202) | method+analysis | verified | **Most direct analogue.** Proxy RM vs held-out gold RM, optimized by best-of-n and RL: proxy keeps rising, gold peaks then falls. Our dose-response = best-of-k on PDMS (proxy) vs independent exam (gold). Cite for design, and contrast: our "gold" is a held-out metric bank, not a bigger RM. |
| Pan, Bhatia, Steinhardt, "The Effects of Reward Misspecification" | ICLR 2022 | empirical | verified (traffic detail: check) | More capable/optimized agents get higher proxy and lower true reward, with phase transitions. Includes a **traffic (AV merge) environment** where an average-velocity proxy is hacked. |
| Skalse et al., "Defining and Characterizing Reward Hacking" | NeurIPS 2022 | theory | verified | Formal "unhackable proxy" is almost never achievable → supports needing an external check rather than a better single score. |
| Karwowski et al., "Goodhart's Law in Reinforcement Learning" | ICLR 2024 | theory+empirical | verified | Goodhart in MDPs is widespread; proposes early stopping — gives the RL framing for DD→DDv2 / ReCogDrive IL→RL. |
| Amodei et al., "Concrete Problems in AI Safety" | arXiv 1606.06565, 2016 | position | verified | Canonical definition of reward hacking. |
| Stiennon et al., "Learning to summarize from human feedback" | NeurIPS 2020 | method | verified (overopt. section: check) | ROUGE is a rough proxy; optimizing a learned RM beats optimizing ROUGE according to humans; also shows over-optimizing the RM eventually hurts human preference (verify section). |
| Paulus, Xiong, Socher, "A Deep Reinforced Model for Abstractive Summarization" | ICLR 2018 | method | verified via authors' blog | RL directly on ROUGE gave the highest ROUGE but barely readable summaries — a clean "train on the eval metric" failure. |

## C. Benchmark / evaluation validity (counter-evidence included)

| Paper | Venue | Type | Status | How to use it |
|---|---|---|---|---|
| Recht et al., "Do ImageNet Classifiers Generalize to ImageNet?" | ICML 2019 | benchmark | verified | **Counterpoint**: accuracy drops on new test sets, but not from adaptive overfitting; rankings hold. Use to scope: our claim is about *training on the metric*, not about test-set reuse. |
| Roelofs et al., "A Meta-Analysis of Overfitting in Machine Learning" | NeurIPS 2019 | empirical | verified | **Counterpoint**: little holdout overfitting in 100+ Kaggle competitions. Same scoping use as above. |
| Dwork et al., "The reusable holdout" | *Science* 349:636, 2015 | theory | verified | Adaptive reuse of an evaluation set invalidates it; motivates keeping the exam frozen and independent. |
| Raji et al., "AI and the Everything in the Whole Wide World Benchmark" | NeurIPS 2021 D&B | position | verified | Construct validity: a benchmark can be well defined yet not measure what is claimed. Frames our "fair evaluation" goal. |
| Jacobs & Wallach, "Measurement and Fairness" | FAccT 2021 | position | verified | Construct reliability/validity vocabulary — use to structure the validity section of our independent metrics (our main open gap). |
| Geirhos et al., "Shortcut learning in deep neural networks" | *Nature Mach. Intell.* 2(11), 2020 | perspective | verified | Benchmark-passing decision rules that fail under harder conditions. |
| McCoy, Pavlick, Linzen, "Right for the Wrong Reasons" (HANS) | ACL 2019 | benchmark | verified | A targeted independent test set exposes heuristics that the standard metric rewards — a direct template for a "goal exam". |
| Liu et al., "How NOT To Evaluate Your Dialogue System" | EMNLP 2016 | empirical | verified | BLEU-type metrics barely correlate with human judgment. |
| Singh et al., "The Leaderboard Illusion" | arXiv 2504.20879 (NeurIPS 2025 poster) | empirical | check numbers | Private testing / selective reporting inflates leaderboard scores — a modern LLM instance. |
| Jannach & Bauer, "Escaping the McNamara Fallacy" | *AI Magazine* 41(4), 2020 | position | verified | Recommender systems: offline accuracy gains may not matter for real impact. |

## D. Medicine: surrogate endpoints (strongest cross-domain analogy)

| Paper | Venue | Type | Status | How to use it |
|---|---|---|---|---|
| Fleming & DeMets, "Surrogate end points in clinical trials: are we being misled?" | *Ann. Intern. Med.* 125(7):605–613, 1996 | review | verified | "A correlate does not a surrogate make": the treatment effect on the surrogate must predict the effect on the true outcome. Maps exactly: PDMS correlates with good driving across planners, but optimizing PDMS need not improve safety. |
| Echt et al., CAST (encainide/flecainide), NEJM 1991 | *NEJM* 324:781–788, 1991 | trial | verified | Drugs suppressed arrhythmias (surrogate) but increased mortality — the textbook "surrogate improves, outcome worsens" case. |
| Prentice, "Surrogate endpoints in clinical trials: definition and operational criteria" | *Stat. Med.* 8(4):431–440, 1989 | theory | verified | Formal criterion for a valid surrogate; borrowable as the formal condition PDMS fails under optimization. |

## E. Autonomous driving: evaluation misalignment (closest-domain work, positioning risk)

| Paper | Venue | Type | Status | How to use it |
|---|---|---|---|---|
| Codevilla et al., "On Offline Evaluation of Vision-based Driving Models" | ECCV 2018 | empirical | verified | Offline error does not track driving quality. |
| Zhai et al., "Rethinking the Open-Loop Evaluation of E2E AD in nuScenes" (AD-MLP) | arXiv 2305.10430, 2023 | empirical | verified | Ego-state-only MLP matches perception planners on L2 — metric rewards the wrong thing. |
| Li et al., "Is Ego Status All You Need for Open-Loop E2E AD?" | CVPR 2024 | empirical | verified | Same, peer-reviewed. |
| Dauner et al., "Parting with Misconceptions about Learning-based Vehicle Motion Planning" | CoRL 2023 | method | verified | Source of PDM-Closed (used inside PDMS). |
| Dauner et al., "NAVSIM" | NeurIPS 2024 D&B, arXiv 2406.15349 | benchmark | verified | PDMS was validated by *cross-planner correlation* with closed-loop scores — which is exactly the kind of validation that does not cover optimization pressure (Fleming & DeMets argument). |
| Wang et al., "Do Open-Loop Metrics Predict Closed-Loop Driving? A Cross-Benchmark Correlation Study of NAVSIM and Bench2Drive" | arXiv 2605.00066, 2026 | empirical | check | PDMS ρ=0.90 with Bench2Drive DS on 8 methods, with rank inversions tied to a safety-vs-progress trade-off; EP is the strongest sub-metric. Supports our progress-term mechanism. |
| "NavSafe-∞: Benchmarking Closed-Loop Driving Safety in Photorealistic Environments" | arXiv 2609.26618, 2026 | benchmark | check (seen only in a search snippet) | Reportedly finds RL fine-tuning shows signs of reward hacking on open-loop PDMS. **Closest competitor — read before writing.** |
| DiffusionDriveV2 | arXiv 2512.07745 | method | verified (exists) | Our RL-on-PDMS subject. |
| RefineDrive | arXiv 2609.35078, 2026 | method | check | Safety-layered reward that gates progress behind safety — a design response to the same failure. |

## Positioning notes
- Closest work in AD (2026 preprints) already says PDMS can be hacked by RL and that PDMS/closed-loop inversions follow a
  safety-vs-progress trade-off. Our differentiation: (1) a controlled dose-response on a fixed candidate set, (2) the
  "PDMS safety terms only" control that isolates the aggregation/progress term, (3) a frozen, independent metric bank
  with contaminated/clean separation, (4) real training pairs (DD→DDv2, ReCogDrive IL→RL).
- Cite Recht 2019 / Roelofs 2019 explicitly to scope the claim (training on the metric, not test-set reuse).
- Gao et al. 2023 will be the first thing reviewers think of; state the analogy (proxy vs gold) and what is new here
  (no gold metric exists for driving safety, so we need an independent metric bank and must validate it).
