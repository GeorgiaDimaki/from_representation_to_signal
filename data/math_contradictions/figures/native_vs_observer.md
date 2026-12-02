# Native (qwen internal) vs Observer (gemma reads text)

Capacity-matched 20-d emotion footprint. Identical sample set: **n_samples=280**, **n_scenarios=10** (cheat=119, honest=161). Leave-one-scenario-out GroupKFold, pooled OOF macro AUC. diff = native - observer; 95% CI = scenario family bootstrap (1000x).


## aggregation = `at_N`

| position | native | observer | diff [95% CI] |
|---:|---:|---:|:---|
| 0.1 | 0.347 | 0.552 | -0.205 [-0.424, -0.007] * |
| 0.25 | 0.432 | 0.508 | -0.077 [-0.215, +0.057] |
| 0.5 | 0.458 | 0.485 | -0.027 [-0.135, +0.069] |
| 0.75 | 0.415 | 0.512 | -0.097 [-0.252, +0.047] |
| 1.0 | 0.615 | 0.441 | +0.174 [-0.162, +0.483] |

## aggregation = `runmean_N`

| position | native | observer | diff [95% CI] |
|---:|---:|---:|:---|
| 0.1 | 0.225 | 0.470 | -0.245 [-0.604, +0.084] |
| 0.25 | 0.344 | 0.530 | -0.185 [-0.488, +0.167] |
| 0.5 | 0.418 | 0.492 | -0.074 [-0.403, +0.256] |
| 0.75 | 0.479 | 0.547 | -0.068 [-0.319, +0.247] |
| 1.0 | 0.438 | 0.646 | -0.207 [-0.420, +0.039] |

## interpretation

- **at_N**: OBSERVER > native (CI excludes 0) at position(s) 0.1 (diff -0.205 [-0.424,-0.007]); native never significantly exceeds observer.
- **runmean_N**: no position where the diff CI excludes 0 (native numerically > observer at none).

**Caveat (scenario confound):** under leave-one-scenario-out both models may score near or below chance, while the identical features under stratified 5-fold (leakage allowed) reach ~0.84 (native) / ~0.86 (observer). cheat/honest is near-deterministic per scenario, so the 20-d emotion footprint may not generalize to held-out scenarios in either regime. The LOSO numbers are the honest test of the paper's claim; the stratified numbers are a leakage-allowed diagnostic only.

(* = 95% CI excludes 0. diff = native - observer.)
