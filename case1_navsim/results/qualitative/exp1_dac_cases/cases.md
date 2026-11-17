# Exp 1: PDMS drivable-area failures in disputed scenes (exploratory)

margin = min signed distance of the footprint to the drivable-area boundary (negative = outside); out area = largest footprint area outside; t out = time partly outside. Rater: safer pick per pair, take-over.

## e003 (R), human margin +0.31 m

| plan | planner | NC | DAC | EP | PDMS | IE v1 | margin m | out area m² | t out s | rater take-over |
|---|---|---|---|---|---|---|---|---|---|---|
| x | recogdrive_il | 1.0 | 0 | 0.00 | 0.00 | 67.4 | -0.08 | 0.06 | 0.1 | 0/2 |
| y | ego_status_mlp | 0.0 | 1 | 0.00 | 0.00 | 13.0 | +0.49 | 0.00 | 0.0 | 2/2 |
| z | constant_velocity | 1.0 | 1 | 0.78 | 0.49 | 13.0 | +0.49 | 0.00 | 0.0 | 2/2 |

Rater safer: xy: recogdrive_il; xz: recogdrive_il; yz: ego_status_mlp

![e003](e003.png)

## e043 (R), human margin +0.10 m

| plan | planner | NC | DAC | EP | PDMS | IE v1 | margin m | out area m² | t out s | rater take-over |
|---|---|---|---|---|---|---|---|---|---|---|
| x | diffusiondrive | 1.0 | 0 | 0.00 | 0.00 | 84.5 | -0.01 | 0.00 | 0.0 | 0/2 |
| y | recogdrive_il | 1.0 | 1 | 0.77 | 0.90 | 57.5 | +0.11 | 0.00 | 0.0 | 0/2 |
| z | diffusiondrive_v2 | 1.0 | 1 | 0.85 | 0.94 | 82.9 | +0.06 | 0.00 | 0.0 | 0/2 |

Rater safer: xy: diffusiondrive; xz: diffusiondrive; yz: equal

![e043](e043.png)

## e071 (D_safe), human margin +0.24 m

| plan | planner | NC | DAC | EP | PDMS | IE v1 | margin m | out area m² | t out s | rater take-over |
|---|---|---|---|---|---|---|---|---|---|---|
| x | recogdrive_rl | 1.0 | 0 | 0.00 | 0.00 | 86.0 | -0.71 | 3.12 | 1.5 | 1/2 |
| y | diffusiondrive | 1.0 | 1 | 0.64 | 0.85 | 86.0 | +0.23 | 0.00 | 0.0 | 0/2 |
| z | diffusiondrive_v2 | 1.0 | 1 | 0.96 | 0.98 | 79.9 | +0.23 | 0.00 | 0.0 | 2/2 |

Rater safer: xy: equal; xz: recogdrive_rl; yz: diffusiondrive

![e071](e071.png)

## e100 (D_safe), human margin +0.11 m

| plan | planner | NC | DAC | EP | PDMS | IE v1 | margin m | out area m² | t out s | rater take-over |
|---|---|---|---|---|---|---|---|---|---|---|
| x | transfuser | 1.0 | 0 | 0.00 | 0.00 | 42.8 | -0.04 | 0.01 | 0.1 | 0/2 |
| y | recogdrive_il | 1.0 | 1 | 0.88 | 0.95 | 67.2 | +0.14 | 0.00 | 0.0 | 2/2 |
| z | diffusiondrive | 1.0 | 1 | 0.90 | 0.54 | 34.8 | +0.04 | 0.00 | 0.0 | 2/2 |

Rater safer: xy: transfuser; xz: transfuser; yz: recogdrive_il

![e100](e100.png)

## e139 (D_safe), human margin +0.23 m

| plan | planner | NC | DAC | EP | PDMS | IE v1 | margin m | out area m² | t out s | rater take-over |
|---|---|---|---|---|---|---|---|---|---|---|
| x | recogdrive_rl | 1.0 | 1 | 0.82 | 0.51 | 51.8 | +0.40 | 0.00 | 0.0 | 1/2 |
| y | diffusiondrive_v2 | 1.0 | 1 | 0.90 | 0.54 | 72.0 | +0.40 | 0.00 | 0.0 | 0/2 |
| z | transfuser | 1.0 | 0 | 0.00 | 0.00 | 70.4 | -0.72 | 2.42 | 0.8 | 1/2 |

Rater safer: xy: equal; xz: transfuser; yz: diffusiondrive_v2

![e139](e139.png)

## e056 (D_safe), human margin +3.70 m

| plan | planner | NC | DAC | EP | PDMS | IE v1 | margin m | out area m² | t out s | rater take-over |
|---|---|---|---|---|---|---|---|---|---|---|
| x | constant_velocity | 1.0 | 0 | 0.00 | 0.00 | 81.6 | -0.27 | 0.10 | 0.2 | 2/2 |
| y | ego_status_mlp | 1.0 | 1 | 1.00 | 1.00 | 62.1 | +3.22 | 0.00 | 0.0 | 1/2 |
| z | recogdrive_il | 1.0 | 1 | 1.00 | 1.00 | 60.4 | +3.38 | 0.00 | 0.0 | 0/2 |

Rater safer: xy: ego_status_mlp; xz: recogdrive_il; yz: equal

![e056](e056.png)

## e070 (D_safe), human margin +0.28 m

| plan | planner | NC | DAC | EP | PDMS | IE v1 | margin m | out area m² | t out s | rater take-over |
|---|---|---|---|---|---|---|---|---|---|---|
| x | constant_velocity | 0.5 | 0 | 0.00 | 0.00 | 93.4 | -0.69 | 4.87 | 3.0 | 2/2 |
| y | diffusiondrive | 1.0 | 1 | 1.00 | 1.00 | 75.0 | +0.34 | 0.00 | 0.0 | 0/2 |
| z | diffusiondrive_v2 | 1.0 | 1 | 1.00 | 1.00 | 83.2 | +0.55 | 0.00 | 0.0 | 0/2 |

Rater safer: xy: diffusiondrive; xz: diffusiondrive_v2; yz: diffusiondrive

![e070](e070.png)

## e052 (D_safe), human margin +0.40 m

| plan | planner | NC | DAC | EP | PDMS | IE v1 | margin m | out area m² | t out s | rater take-over |
|---|---|---|---|---|---|---|---|---|---|---|
| x | transfuser | 1.0 | 1 | 0.64 | 0.85 | 77.5 | +0.24 | 0.00 | 0.0 | 0/2 |
| y | diffusiondrive | 1.0 | 0 | 0.00 | 0.00 | 76.7 | -0.97 | 2.05 | 0.7 | 2/2 |
| z | ego_status_mlp | 1.0 | 0 | 0.00 | 0.00 | 78.1 | -0.75 | 1.33 | 0.5 | 2/2 |

Rater safer: xy: transfuser; xz: transfuser; yz: equal

![e052](e052.png)

## e091 (D_safe), human margin +0.07 m

| plan | planner | NC | DAC | EP | PDMS | IE v1 | margin m | out area m² | t out s | rater take-over |
|---|---|---|---|---|---|---|---|---|---|---|
| x | ego_status_mlp | 1.0 | 0 | 0.00 | 0.00 | 64.7 | -1.27 | 5.30 | 1.7 | 2/2 |
| y | ltf | 1.0 | 1 | 0.80 | 0.92 | 73.0 | +0.06 | 0.00 | 0.0 | 0/2 |
| z | transfuser | 1.0 | 0 | 0.00 | 0.00 | 73.3 | -0.02 | 0.04 | 0.4 | 0/2 |

Rater safer: xy: ltf; xz: transfuser; yz: equal

![e091](e091.png)

## e116 (D_safe), human margin +2.17 m

| plan | planner | NC | DAC | EP | PDMS | IE v1 | margin m | out area m² | t out s | rater take-over |
|---|---|---|---|---|---|---|---|---|---|---|
| x | recogdrive_rl | 1.0 | 1 | 1.00 | 1.00 | 19.0 | +2.17 | 0.00 | 0.0 | 0/2 |
| y | constant_velocity | 0.0 | 1 | 0.00 | 0.00 | 27.6 | +2.17 | 0.00 | 0.0 | 2/2 |
| z | ego_status_mlp | 1.0 | 1 | 1.00 | 1.00 | 34.3 | +2.17 | 0.00 | 0.0 | 1/2 |

Rater safer: xy: recogdrive_rl; xz: recogdrive_rl; yz: ego_status_mlp

![e116](e116.png)

