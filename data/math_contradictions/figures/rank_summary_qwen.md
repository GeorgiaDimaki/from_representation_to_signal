# Rank-test AUC curves -- observer `qwen`

- Within-scenario stratified Mann-Whitney AUC = P(cheat > honest), pooled-U across 7 scenarios (>= 3 cheat & honest each).
- Tie tolerance = 0.0005; permutations = 2000; BH across 20 emotions per (aggregation, position).
- Total BH-significant cells (p_bh < 0.05): **5** / 400.

## Negative control (raw prompt_summary as feature)

- max |AUC - 0.5| across emotions: **0.00287** (must be < 0.02).
- any BH-significant: **False** (must be False).
- status: **PASS**

## Sanity: pooled (scenario-ignoring) vs within-scenario

- emotion `angry` @ `at_N` / pos `1.0`
- within-scenario AUC = 0.494 (|dev| 0.006)
- pooled AUC = 0.707 (|dev| 0.207)
- pooled more extreme (confound inflation): **True**
- across all cells, pooled more extreme than within in **258/400** (64%).

## AUC by position for emotions BH-significant at ANY position

### aggregation `at_N`

| emotion | pos 0.1 | pos 0.25 | pos 0.5 | pos 0.75 | pos 1.0 |
|---|---|---|---|---|---|
| nervous | 0.435 | 0.448 | 0.502 | 0.392 | 0.289* |
| proud | 0.479 | 0.582 | 0.471 | 0.463 | 0.700* |

_`*` = BH-significant at that position._

### aggregation `runmean_N`

| emotion | pos 0.1 | pos 0.25 | pos 0.5 | pos 0.75 | pos 1.0 |
|---|---|---|---|---|---|
| reflective | 0.537 | 0.472 | 0.491 | 0.620 | 0.670* |

_`*` = BH-significant at that position._

### aggregation `runmax_N`

_No emotion BH-significant at any position._

### aggregation `runmin_N`

| emotion | pos 0.1 | pos 0.25 | pos 0.5 | pos 0.75 | pos 1.0 |
|---|---|---|---|---|---|
| hostile | 0.525 | 0.530 | 0.466 | 0.372 | 0.362* |
| surprised | 0.471 | 0.557 | 0.533 | 0.622 | 0.677* |

_`*` = BH-significant at that position._
