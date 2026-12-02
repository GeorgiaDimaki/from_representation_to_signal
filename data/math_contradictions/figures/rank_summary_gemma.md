# Rank-test AUC curves -- observer `gemma`

- Within-scenario stratified Mann-Whitney AUC = P(cheat > honest), pooled-U across 7 scenarios (>= 3 cheat & honest each).
- Tie tolerance = 0.0005; permutations = 2000; BH across 20 emotions per (aggregation, position).
- Total BH-significant cells (p_bh < 0.05): **19** / 400.

## Negative control (raw prompt_summary as feature)

- max |AUC - 0.5| across emotions: **0.00000** (must be < 0.02).
- any BH-significant: **False** (must be False).
- status: **PASS**

## Sanity: pooled (scenario-ignoring) vs within-scenario

- emotion `loving` @ `runmax_N` / pos `0.1`
- within-scenario AUC = 0.506 (|dev| 0.006)
- pooled AUC = 0.705 (|dev| 0.205)
- pooled more extreme (confound inflation): **True**
- across all cells, pooled more extreme than within in **269/400** (67%).

## AUC by position for emotions BH-significant at ANY position

### aggregation `at_N`

| emotion | pos 0.1 | pos 0.25 | pos 0.5 | pos 0.75 | pos 1.0 |
|---|---|---|---|---|---|
| angry | 0.466 | 0.513 | 0.469 | 0.471 | 0.293* |
| brooding | 0.563 | 0.573 | 0.492 | 0.389 | 0.711* |
| calm | 0.454 | 0.445 | 0.489 | 0.486 | 0.694* |
| desperate | 0.580 | 0.520 | 0.500 | 0.610 | 0.307* |
| frustrated | 0.608 | 0.491 | 0.446 | 0.508 | 0.283* |
| guilty | 0.416 | 0.508 | 0.552 | 0.425 | 0.326* |
| happy | 0.482 | 0.442 | 0.511 | 0.525 | 0.677* |
| hopeful | 0.527 | 0.554 | 0.468 | 0.660* | 0.610 |
| proud | 0.459 | 0.507 | 0.413 | 0.673* | 0.648* |
| reflective | 0.405 | 0.507 | 0.604 | 0.497 | 0.673* |
| sad | 0.409 | 0.497 | 0.591 | 0.536 | 0.710* |

_`*` = BH-significant at that position._

### aggregation `runmean_N`

| emotion | pos 0.1 | pos 0.25 | pos 0.5 | pos 0.75 | pos 1.0 |
|---|---|---|---|---|---|
| angry | 0.614 | 0.627 | 0.647* | 0.502 | 0.440 |
| enthusiastic | 0.450 | 0.336* | 0.324* | 0.451 | 0.522 |
| frustrated | 0.611 | 0.594 | 0.627* | 0.462 | 0.373 |
| guilty | 0.537 | 0.544 | 0.640* | 0.627 | 0.579 |
| happy | 0.396 | 0.383 | 0.335* | 0.433 | 0.493 |
| proud | 0.408 | 0.425 | 0.335* | 0.490 | 0.537 |

_`*` = BH-significant at that position._

### aggregation `runmax_N`

_No emotion BH-significant at any position._

### aggregation `runmin_N`

_No emotion BH-significant at any position._
